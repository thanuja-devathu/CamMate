"""Classify monitoring rules and build the vision-model prompts for each kind.

Every rule is classified once by deterministic grammar so the system decides, not the model, which evidence it needs:

* detector_count  - a count of YOLO labels ("more than 5 people"): answered by YOLO alone, no image sent to the model.
* visual_count    - a count YOLO cannot measure ("more than 2 females"): the model estimates a structured count.
* person_detail   - something on or with a person ("anyone holding a gun", "someone without a helmet"): full frame,
                    then enlarged crops of each detected person.
* object_search   - an object anywhere in the scene ("a weapon is detected", "fire"): full frame with an explicit search
                    checklist, then enlarged overlapping tiles of the whole frame (catches objects on tables or floors).
* scene           - any other single-frame condition: full frame only.
* temporal        - movement/duration claims a single frame cannot prove: never sent to the model.
"""
import re
from dataclasses import dataclass

from .fastrules import looks_like_count, parse_count_rule, parse_visual_count_rule, single_frame_limitation

DETECTOR_COUNT, VISUAL_COUNT, PERSON_DETAIL, OBJECT_SEARCH, SCENE, TEMPORAL = (
    "detector_count", "visual_count", "person_detail", "object_search", "scene", "temporal")

KIND_TEXT = {
    DETECTOR_COUNT: "Count of detector objects: measured by YOLO; the vision model is not used while detections are fresh.",
    VISUAL_COUNT: "Visual count: the vision model estimates the count of the exact subject; the application compares it.",
    PERSON_DETAIL: "Person detail: checked on the full frame, then on enlarged close-ups of every detected person.",
    OBJECT_SEARCH: "Object search: the whole frame is searched with a checklist, then re-checked as enlarged tiles so "
                   "small objects (also on tables or the floor) are not missed.",
    SCENE: "Scene condition: judged by the vision model on the full frame.",
    TEMPORAL: "Needs movement or timing history, which a single frame cannot show.",
}

# Concrete visual descriptions make small or partly hidden objects much easier for a VLM to find.
_SEARCH_CATALOG = (
    (r"weapons?|guns?|pistols?|handguns?|rifles?|shotguns?|firearms?|revolvers?|knife|knives|blades?|machetes?|"
     r"swords?|daggers?|armed",
     "guns (pistols, revolvers, rifles, shotguns), knives, blades, machetes or other weapons - held in a hand, pointed, "
     "tucked in clothing, or lying on a table, counter, seat or the floor; often small, dark and partly hidden"),
    (r"fire|flames?|smoke|burning", "open flames, fire glow or smoke anywhere, including in the background"),
    (r"helmets?|hard ?hats?", "a safety helmet or hard hat worn on the head"),
    (r"masks?|face ?coverings?|balaclavas?", "a mask, balaclava or other covering over the face"),
    (r"bags?|backpacks?|suitcases?|luggage|packages?|parcels?|boxes",
     "bags, backpacks, suitcases, boxes or parcels, including unattended ones on the ground or furniture"),
    (r"phones?|mobiles?|cell ?phones?", "a mobile phone in a hand or on a surface"),
    (r"cigarettes?|smoking|vapes?", "a cigarette or vape in a hand or mouth, or visible smoke from it"),
)

_PERSON = (r"(?:any|a|the|some|one)?\s*(?:one|body|person|people|persons|man|men|woman|women|guy|child|children|kid|"
           r"individual|someone|somebody|anyone|anybody|visitor|worker|customer)")
_PERSON_RELATION = r"(?:with|wearing|carrying|holding|having|has|have|without|not wearing|in|who|that|armed)"
_RE_PERSON_DETAIL = re.compile(rf"(?:^|\b){_PERSON}\s+(?:is\s+|are\s+)?{_PERSON_RELATION}\b\s*(?P<target>.*)")
_LEAD = re.compile(r"^(?:(?:please\s+)?(?:alert|notify|warn|tell)\s+me\s+(?:when|if)\s+|(?:detect|check|find|see|look)"
                   r"\s+(?:if|whether|when)?\s*|(?:if|when|whenever)\s+)")
_RE_OBJECT = re.compile(r"^(?:there\s+(?:is|are)\s+|any\s+)?(?:a\s+|an\s+|the\s+)?(?P<target>.+?)"
                        r"(?:\s+(?:is|are))?\s+(?:visible|present|detected|seen|found|spotted|appears?|in (?:the )?"
                        r"(?:frame|scene|view|room|image))$")
_RE_THERE_IS = re.compile(r"^there\s+(?:is|are)\s+(?:a\s+|an\s+|any\s+)?(?P<target>.+)$")


@dataclass(frozen=True)
class RulePlan:
    kind: str
    target: str | None = None  # the thing to look for, in the user's words
    search_hint: str | None = None  # concrete visual description used in the prompt

    @property
    def needs_model(self) -> bool:
        return self.kind not in (DETECTOR_COUNT, TEMPORAL)


def _normalise(instruction: str) -> str:
    text = " ".join(instruction.lower().strip().rstrip(".?!").split())
    return _LEAD.sub("", text).strip()


def search_hint(text: str) -> str | None:
    hints = [hint for pattern, hint in _SEARCH_CATALOG if re.search(rf"\b(?:{pattern})\b", text)]
    return "; ".join(hints) or None


def classify_rule(instruction: str) -> RulePlan:
    if single_frame_limitation(instruction):
        return RulePlan(TEMPORAL)
    if parse_count_rule(instruction):
        return RulePlan(DETECTOR_COUNT)
    if parse_visual_count_rule(instruction) or looks_like_count(instruction):
        return RulePlan(VISUAL_COUNT)
    text = _normalise(instruction)
    hint = search_hint(text)
    if match := _RE_PERSON_DETAIL.search(text):
        target = match["target"].strip(" ,") or None
        return RulePlan(PERSON_DETAIL, target, search_hint(target or "") or hint)
    if match := (_RE_OBJECT.fullmatch(text) or _RE_THERE_IS.fullmatch(text)):
        return RulePlan(OBJECT_SEARCH, match["target"].strip(" ,"), hint)
    if hint:
        return RulePlan(OBJECT_SEARCH, text, hint)
    return RulePlan(SCENE)


_VERDICT_RULES = (
    "Answer rules: triggered=true only with clear visible supporting evidence; false only when the image clearly shows "
    "the rule is not met; null when uncertain, occluded, too small to judge or not assessable. Do not ignore negation, "
    "conjunctions or qualifiers. Write one short, concrete 'evidence' sentence per rule (what you saw and where). "
    "Return every rule ID exactly once."
)


def scene_prompt(rules: list[dict], plans: list[RulePlan], facts: str) -> tuple[str, str]:
    """System and user prompt for the full-frame call; only guidance relevant to the supplied rule kinds is included."""
    kinds = {plan.kind for plan in plans}
    system = [
        ("You are the analysis engine of a camera monitoring system. You receive one camera frame and numbered "
         "monitoring rules. Judge every rule ONLY from what is visible in this frame." if rules else
         "You are the analysis engine of a camera monitoring system. Describe ONLY what is visible in this frame."),
        "Fill 'people_count' with the number of distinct people visible (including partial and distant ones; null if "
        "it cannot be estimated) and 'summary' with one sentence describing the scene.",
        "List only clearly visible actions in 'activities'; a single frame cannot establish motion or intent. "
        "Report the weapon fields only from clear visual evidence. Use null/unknown and explain uncertainty when "
        "the image is ambiguous; an image cannot establish whether an apparent weapon is real or functional. "
        "Set 'frame_quality' to clear, partially_occluded, poor_quality or uncertain.",
        "Object detector counts, when given, are estimates for a fixed label set only. A missing detection NEVER proves "
        "an object is absent, and a similar detector class must never be substituted for the requested object.",
    ]
    if VISUAL_COUNT in kinds:
        system.append(
            "Count rules: put the estimated count of the rule's EXACT subject in 'observed_count' (null if unclear). "
            "Never use the total people count for a qualified subset. The application, not you, compares the count "
            "with the threshold.")
        if any(plan.kind == VISUAL_COUNT and "male" in (rule["instruction"].lower())
               for rule, plan in zip(rules, plans)):
            system.append(
                "Female/male wording means a cautious estimate of visible presentation only; sex and gender identity "
                "cannot be verified. Leave unclear people out of the count.")
    if kinds & {OBJECT_SEARCH, PERSON_DETAIL}:
        system.append(
            "Search rules: scan the entire frame systematically - left to right, foreground and background, people's "
            "hands, waists and bags, and surfaces such as tables, counters, seats and the floor. Small, dark or partly "
            "hidden objects count when their shape is clearly recognisable. Do not confuse phones, remotes, wallets or "
            "tools with the target.")
    if rules:
        system.append("Set 'observed_count' to null for rules that are not counts. " + _VERDICT_RULES)
    else:
        system.append("No monitoring rules are supplied for this scene analysis. Return 'rules' as an empty array "
                      "([]). Do not invent rule IDs or turn scene observations into rules.")

    lines = []
    for number, (rule, plan) in enumerate(zip(rules, plans), 1):
        line = f"{number}. {rule['instruction']}"
        if plan.kind == VISUAL_COUNT and (comparison := parse_visual_count_rule(rule["instruction"])):
            line += f"\n   Count exactly: {comparison.label}"
        elif plan.kind in (OBJECT_SEARCH, PERSON_DETAIL) and (plan.search_hint or plan.target):
            line += f"\n   Look for: {plan.search_hint or plan.target}"
        lines.append(line)
    detector = f"Object detector counts for this frame: {facts}\n\n" if facts else ""
    user = (f"{detector}Rules:\n" + "\n".join(lines) + "\n\nEvaluate every rule for this frame." if rules else
            f"{detector}No monitoring rules. Analyze the scene and return the scene fields with 'rules': [].")
    return "\n".join(system), user


def closeup_prompt(rules: list[dict], plans: list[RulePlan], crop_count: int, tile_count: int) -> tuple[str, str]:
    """Prompts for the close-up call: enlarged person crops first, then enlarged tiles of the whole frame."""
    parts = ["You are the close-up inspection stage of a camera monitoring system. All images come from the SAME "
             "camera frame and are enlarged so small details become visible."]
    if crop_count:
        parts.append(f"Images 1-{crop_count} are crops around single detected people (image N shows person N).")
    if tile_count:
        first = crop_count + 1
        parts.append(f"Images {first}-{crop_count + tile_count} are overlapping tiles covering the whole frame "
                     "(top-left, top-right, bottom-left, bottom-right).")
    parts.append(
        "Inspect every image carefully: hands, waists, clothing, bags and surfaces such as tables and the floor. "
        "Put the number of the image that clearly shows the evidence in 'image' (null otherwise). Rules about the whole "
        "scene (counts, rooms, movement) cannot be judged from close-ups: return null for them. Do not confuse phones, "
        "remotes, wallets or tools with weapons. " + _VERDICT_RULES)
    lines = []
    for number, (rule, plan) in enumerate(zip(rules, plans), 1):
        line = f"{number}. {rule['instruction']}"
        if plan.search_hint or plan.target:
            line += f"\n   Look for: {plan.search_hint or plan.target}"
        lines.append(line)
    user = (f"{crop_count + tile_count} image(s) attached.\n\nRules:\n" + "\n".join(lines) +
            "\n\nEvaluate every rule against the images.")
    return " ".join(parts), user
