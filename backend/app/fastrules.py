"""Recognises plain count rules that can use the detector's live estimates.

"alert me when more than 5 people are visible"  -> instant, no vision-model call
"more than 5 people near the door"              -> not recognised (extra condition), goes to the vision model

Matching is deliberately conservative: if any words are left over after removing the count condition and filler,
the rule is NOT treated as a plain count rule.
"""
import re
from dataclasses import dataclass
from functools import lru_cache

NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}

# COCO classes the default YOLO model can detect. The parser accepts each one (singular and plural) so those counts
# are measured by the detector instead of estimated by the vision model.
COCO = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)
_IRREGULAR_PLURALS = {"person": "people", "knife": "knives", "sheep": "sheep", "mouse": "mice", "skis": "skis",
                      "scissors": "scissors", "broccoli": "broccoli", "tv": "tvs"}


def _plural_name(label: str) -> str:
    *head, last = label.split(" ")
    last = _IRREGULAR_PLURALS.get(last) or (last + "es" if last.endswith(("s", "x", "ch", "sh")) else last + "s")
    return " ".join([*head, last])


# words people use -> COCO class name reported by YOLO
LABELS = {"vehicles": "vehicle", "vehicle": "vehicle"}
for _name in COCO:
    LABELS[_name] = LABELS[_plural_name(_name)] = _name
LABELS.update({
    "persons": "person", "humans": "person", "human": "person", "individuals": "person", "individual": "person",
    "motorbikes": "motorcycle", "motorbike": "motorcycle", "phones": "cell phone", "phone": "cell phone",
    "cellphones": "cell phone", "cellphone": "cell phone", "televisions": "tv", "television": "tv",
    "sofas": "couch", "sofa": "couch",
})

VEHICLE_LABELS = ("car", "truck", "bus", "motorcycle", "bicycle")

PREFIX_OPS = {
    "more than": "gt", "over": "gt", "above": "gt", "greater than": "gt", "exceed": "gt", "exceeds": "gt",
    "exceeding": "gt", ">": "gt",
    "at least": "ge", "no fewer than": "ge", "no less than": "ge", "not less than": "ge", "minimum of": "ge", ">=": "ge",
    "fewer than": "lt", "less than": "lt", "under": "lt", "below": "lt", "<": "lt",
    "at most": "le", "no more than": "le", "not more than": "le", "maximum of": "le", "<=": "le",
    "exactly": "eq", "==": "eq", "=": "eq",
}
POSTFIX_OPS = {"or more": "ge", "or greater": "ge", "+": "ge", "or fewer": "le", "or less": "le"}

FILLER = set("""
alert notify notification warn tell alarm sound me us i we please when whenever if once there are is be being visible
present in the a an frame scene camera area view feed becomes become gets get goes go rises increases reach reaches
detected seen here then of number count ever want to know that are were it for on at appear appears
total trigger
""".split())

_NUM = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"
_LAB = r"(" + "|".join(sorted(LABELS, key=len, reverse=True)) + r")"
_PRE = "(" + "|".join(re.escape(operator) for operator in sorted(PREFIX_OPS, key=len, reverse=True)) + ")"
_POST = "(" + "|".join(re.escape(operator) for operator in sorted(POSTFIX_OPS, key=len, reverse=True)) + ")"
RE_PRE = re.compile(rf"(?<!\w){_PRE}\s*{_NUM}\s+{_LAB}\b")
RE_POST = re.compile(rf"(?<!\w){_NUM}\s*{_POST}\s*{_LAB}\b")
RE_LABEL_FIRST = re.compile(rf"(?<!\w){_LAB}\s*(?:count\s*)?(?:(?:is|are|becomes|goes)\s+)?{_PRE}\s*{_NUM}\b")
RE_BARE = re.compile(rf"(?<![\w.+-]){_NUM}\s+{_LAB}\b")
RE_ANY_DIGIT_OR_WORD = re.compile(r"[a-z0-9]+")
RE_COUNT_LIKE = re.compile(rf"(?<!\w){_PRE}\s*{_NUM}\b|(?<!\w){_NUM}\s*{_POST}|(?<![\w.+-]){_NUM}\s+[a-z]")


def looks_like_count(instruction: str) -> bool:
    """True if the rule asks for a number of things (used to warn that non-detector counts are estimates)."""
    return bool(RE_COUNT_LIKE.search(" ".join(instruction.lower().split())))

OP_TEXT = {"gt": "more than", "ge": "at least", "lt": "fewer than", "le": "at most", "eq": "exactly"}

TEMPORAL = re.compile(
    r"\b(?:enters?|entered|entering|exits|exited|exiting|leaves|leaving|arrives?|arrived|arriving|"
    r"departs?|departed|departing|loiters?|loitering|crosses|crossed|opens|closes)\b"
    r"|\b(?:is|are|was|were|starts?|stops?)\s+(?:running|crossing|moving)\b"
    r"|\b(?:faster|slower|longer)\s+than\b"
    r"|\b(?:for|within|last|past|after|before|every)\s+(?:the\s+)?"
    r"(?:\d+(?:\.\d+)?|a|an|few|several|" + "|".join(NUMBER_WORDS) + r")\s+(?:seconds?|minutes?|hours?)\b",
    re.IGNORECASE,
)


def single_frame_limitation(instruction: str) -> str | None:
    if TEMPORAL.search(instruction):
        return ("This rule requires movement history or timing, but monitoring currently checks individual frames. "
                "Use a visible-state condition (for example, 'a person is visible near the door') "
                "or add tracking/time-window analysis first.")
    return None


def face_rule_limitation(instruction: str) -> str | None:
    words = set(re.findall(r"[a-z0-9]+", instruction.lower()))
    presence_words = set("""alert notify warn tell me us my i you when whenever if please look for watch find match
        same person face someone somebody anyone man woman guy lady this that the a an as in into reference image photo
        picture camera feed frame view video footage stream scene is are be becomes become visible present here there
        appears appear appearing detected detect see seen sees spot spotted recognize recognise recognized recognised
        identify identified notice noticed show shows showing up come comes coming came arrive arrives arriving
        enter enters entering""".split())
    if words - presence_words:
        return ("Face matching checks only whether the reference person is visible. Extra conditions, negation, "
                "counts or actions are not supported for face rules; use 'alert me when this person is visible'.")
    return None


@dataclass(frozen=True)
class CountRule:
    label: str
    op: str
    n: int

    @property
    def labels(self) -> tuple[str, ...]:
        return VEHICLE_LABELS if self.label == "vehicle" else (self.label,)

    def count(self, counts: dict[str, int]) -> int:
        return sum(counts.get(label, 0) for label in self.labels)

    def matches(self, count: int) -> bool:
        return {"gt": count > self.n, "ge": count >= self.n, "lt": count < self.n,
                "le": count <= self.n, "eq": count == self.n}[self.op]

    def describe(self) -> str:
        return f"{OP_TEXT[self.op]} {self.n} {plural(self.label, self.n)}"


def plural(label: str, n: int) -> str:
    if n == 1 or label.endswith(" people"):
        return label
    return "vehicles" if label == "vehicle" else _plural_name(label)


def _to_int(token: str) -> int:
    return int(token) if token.isdigit() else NUMBER_WORDS[token]


@lru_cache(maxsize=512)
def parse_count_rule(instruction: str) -> CountRule | None:
    text = " ".join(instruction.lower().replace("?", " ").replace(",", " ").replace(".", " ").split())
    if m := RE_PRE.search(text):
        rule = CountRule(LABELS[m.group(3)], PREFIX_OPS[m.group(1)], _to_int(m.group(2)))
    elif m := RE_POST.search(text):
        rule = CountRule(LABELS[m.group(3)], POSTFIX_OPS[m.group(2)], _to_int(m.group(1)))
    elif m := RE_LABEL_FIRST.search(text):
        rule = CountRule(LABELS[m.group(1)], PREFIX_OPS[m.group(2)], _to_int(m.group(3)))
    elif m := RE_BARE.search(text):
        rule = CountRule(LABELS[m.group(2)], "eq", _to_int(m.group(1)))
    else:
        return None
    leftover = [w for w in RE_ANY_DIGIT_OR_WORD.findall(text[: m.start()] + " " + text[m.end():]) if w not in FILLER]
    return rule if not leftover else None


_VISUAL_SUBJECT = r"([a-z]+(?:[ -][a-z]+)*?)"
_VISUAL_PRE = re.compile(rf"(?<!\w){_PRE}\s*{_NUM}\s+{_VISUAL_SUBJECT}$")
_VISUAL_POST = re.compile(rf"(?<!\w){_NUM}\s*{_POST}\s*{_VISUAL_SUBJECT}$")
_VISUAL_LABEL_FIRST = re.compile(
    rf"^{_VISUAL_SUBJECT}\s+(?:count\s*)?(?:(?:is|are|becomes|goes)\s+)?{_PRE}\s*{_NUM}$")
_VISUAL_BARE = re.compile(rf"{_NUM}\s+{_VISUAL_SUBJECT}$")
_PRESENTATION_LABELS = {
    "females": "female-presenting people", "female": "female-presenting people",
    "women": "female-presenting people", "woman": "female-presenting people",
    "males": "male-presenting people", "male": "male-presenting people",
    "men": "male-presenting people", "man": "male-presenting people",
}


@lru_cache(maxsize=512)
def parse_visual_count_rule(instruction: str) -> CountRule | None:
    """Extract one comparison, defaulting bare counts to equality; the model only estimates the subject."""
    measured = parse_count_rule(instruction)
    if measured:
        return measured
    words = instruction.lower().strip().rstrip(".?!").split()
    while words and words[0] in FILLER and not RE_COUNT_LIKE.match(" ".join(words)):
        words.pop(0)
    while words and words[-1] in FILLER:
        words.pop()
    text = " ".join(words)
    if match := _VISUAL_PRE.fullmatch(text):
        subject, operator, threshold = match[3], PREFIX_OPS[match[1]], _to_int(match[2])
    elif match := _VISUAL_POST.fullmatch(text):
        subject, operator, threshold = match[3], POSTFIX_OPS[match[2]], _to_int(match[1])
    elif match := _VISUAL_LABEL_FIRST.fullmatch(text):
        subject, operator, threshold = match[1], PREFIX_OPS[match[2]], _to_int(match[3])
    elif match := _VISUAL_BARE.fullmatch(text):
        subject, operator, threshold = match[2], "eq", _to_int(match[1])
    else:
        return None
    if set(subject.split()) & {"and", "or", "not", "no", "without", "except", "unless", "than", "then"}:
        return None
    subject = re.sub(r"\s+(?:count|is|are|becomes|goes)$", "", subject)
    subject = re.sub(r"^(male|female)s?\s+(?:persons?|people)$", r"\1", subject)
    return CountRule(_PRESENTATION_LABELS.get(subject, subject), operator, threshold)


def presence_label(instruction: str) -> str | None:
    """A narrow positive-presence grammar; absence, counts and extra conditions must not be rewritten."""
    text = " ".join(instruction.lower().strip().rstrip(".?!").split())
    text = re.sub(r"^(?:(?:alert|notify|warn)\s+me\s+(?:when|if)\s+)", "", text)
    patterns = (
        r"(?:someone|somebody|a person|a man|a woman)\s+(?:is\s+)?(?:with|wearing|carrying|holding)\s+(?:a |an )?(.+)",
        r"(?:a |an )?(.+?)(?:\s+is)?\s+(?:visible|present)",
    )
    for pattern in patterns:
        if match := re.fullmatch(pattern, text):
            return LABELS.get(match[1])
    return None
