"""Validate one image at a time; frame references and totals are rendered by the server."""
import json
import re

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from .model_contracts import parse_json
from .ollama_client import OllamaClient, OllamaError


class FrameAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation: StrictStr = Field(min_length=1, max_length=1600)


FRAME_ANSWER_SCHEMA = FrameAnswer.model_json_schema()
FRAME_REFERENCE = re.compile(
    r"\b(?:frames?|images?|photos?|pictures?|timestamps?)\s*(?:number\s*|#\s*)?(?:\d+|one|two|three|four|five|six|seven|eight)\b"
    r"|\b\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:s|secs?|seconds?|minutes?)\b", re.I)
EVIDENCE_METADATA = re.compile(
    r"one (?:live )?frame frozen|when the question reached the server|playback may have moved on|"
    r"frames sampled (?:across|at)|reusing the previous analysis frames|"
    r"visible people \((?:YOLO|model) estimate\)|model description \(may be inaccurate\)", re.I)


def conversation_history(history: list[dict]) -> list[dict]:
    cleaned = []
    for entry in history[-8:]:
        if entry.get("role") not in ("user", "assistant") or not isinstance(entry.get("content"), str):
            continue
        content = entry["content"][:6000]
        if entry["role"] == "assistant":
            content = content.replace("Model description (may be inaccurate): ", "")
            content = "\n".join(line for line in content.splitlines()
                                if not EVIDENCE_METADATA.search(line)
                                and not re.match(r"^Frame \d+ \(", line))
        if content.strip():
            cleaned.append({"role": entry["role"], "content": content.strip()})
    return cleaned

CHAT_SYSTEM = (
    "You analyse exactly ONE attached camera image. Use prior chat to understand follow-up references such as "
    "'that device', 'it', or 'the person', but verify every visual claim against the attached image. "
    "Previous assistant answers may be wrong: correct them instead of repeating them. "
    "Do not repeat capture notes, playback messages, or other application metadata as an observation. "
    "Answer the question only from clearly visible evidence. Describe positions, clothing, setting and visible "
    "posture. Do not invent intent, identity, unseen events, movement history, entering or leaving. "
    "A still image cannot establish what changed over time. Say when a question cannot be answered from it. "
    "In observation, answer the user's current question directly, including any requested counts, colours, "
    "clothing details, explanations or uncertainty. Do not substitute a scene summary or presentation breakdown "
    "for an attribute question. References such as 'the male person' identify the subject of the question, "
    "not a request to classify everyone. Use at most three short sentences, without frame numbers, timestamps "
    "or a timeline; the server supplies these. Optional rolling history is separate from the attached image and "
    "may help only with questions about prior observations; never use it to assert what is visible now. "
    "Describe only the clearest visible details, not speculative objects, light sources or intentions. "
    "For an object someone is holding, describe visible shape and parts and identify it as specifically as the image "
    "supports, rather than automatically calling it a device. A visible barrel and grip may support 'appears to be "
    "a handgun'; a lens may support 'camera'. Do not assume either from the question. If unclear, say so. "
    "An image alone cannot confirm whether an apparent firearm is real, a replica, or functional. "
    "Counts are estimates. Do not classify people by presentation unless explicitly asked. If asked, sex and gender "
    "identity cannot be verified from an image; estimate visible presentation cautiously, keep unclear people in "
    "an unknown category, and say when a breakdown cannot be determined. If giving a breakdown, its categories "
    "must sum to the visible total. Never force unclear people into a category."
)


async def answer_frame(ollama: OllamaClient, question: str, frame: dict, history: list[dict],
                       frame_context: str | None = None) -> str:
    detected = frame["detected"]
    facts = ""
    if detected is not None:
        facts = ("\nYOLO box counts measured on this exact image (estimates, may miss people): "
                 + json.dumps(detected)
                 + ". A missing object detection is not proof of absence.")
        facts += " Use these as supporting context when relevant; state uncertainty if the image disagrees."
    messages = [{"role": "system", "content": CHAT_SYSTEM + facts +
                 "\nPrior chat is question context only, never evidence of this image or other frames."}]
    if frame_context:
        messages.append({"role": "system", "content": frame_context})
    messages.extend(conversation_history(history))
    messages.append({"role": "user", "content": question, "images": [frame["image"].split(",", 1)[1]]})
    for attempt in range(2):
        raw = await ollama.chat(messages, FRAME_ANSWER_SCHEMA)
        try:
            answer = FrameAnswer.model_validate(parse_json(raw))
            if not answer.observation.strip():
                raise ValueError("observation is empty")
            if FRAME_REFERENCE.search(answer.observation):
                raise ValueError("observation cites a frame or timestamp not owned by the model")
            if EVIDENCE_METADATA.search(answer.observation):
                raise ValueError("observation repeats application metadata instead of answering the visual question")
        except ValueError as error:
            if attempt:
                raise OllamaError(f"Model frame answer failed validation after a correction attempt: {error}") from error
            messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Validation failed: {error}. Return corrected JSON for the SAME image. "
                 "Answer the original question in observation, without timestamps, frame references or "
                 "application metadata. Include requested counts or attributes when visible."},
            ])
            continue
        break

    return f"Frame {frame['id']} ({frame['label']}):\n" + answer.observation.strip()
