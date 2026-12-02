"""What the rule engine asks the vision model and the exact JSON shape it must answer with."""
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, field_validator


class RuleVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: StrictInt = Field(ge=1)
    evidence: StrictStr = Field(min_length=1)
    triggered: StrictBool | None
    observed_count: StrictInt | None = Field(ge=0)


class SceneVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    people_count: StrictInt | None = Field(ge=0)
    summary: StrictStr = Field(min_length=1)
    activities: list[StrictStr] = Field(default_factory=list, max_length=12)
    weapon_visible: StrictBool | None = None
    weapon_type: Literal["handgun", "rifle", "knife", "other", "unknown"] = "unknown"
    person_holding_weapon: StrictBool | None = None
    threatening_action_visible: StrictBool | None = None
    weapon_confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    weapon_evidence: StrictStr = ""
    weapon_uncertainty: StrictStr = ""
    frame_quality: Literal["clear", "partially_occluded", "poor_quality", "uncertain"] = "uncertain"
    rules: list[RuleVerdict]

    @field_validator("weapon_type", "frame_quality", mode="before")
    @classmethod
    def _null_means_unknown(cls, value, info):
        if value is None:
            return "unknown" if info.field_name == "weapon_type" else "uncertain"
        return value

    @field_validator("weapon_evidence", "weapon_uncertainty", mode="before")
    @classmethod
    def _null_text_is_empty(cls, value):
        return "" if value is None else value


class ReferenceVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence: StrictStr = Field(min_length=1)
    match: StrictBool | None


class CloseupRuleVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: StrictInt = Field(ge=1)
    evidence: StrictStr = Field(min_length=1)
    triggered: StrictBool | None
    image: StrictInt | None = Field(ge=1)


class CloseupVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rules: list[CloseupRuleVerdict]


RULES_SCHEMA = SceneVerdict.model_json_schema()
NO_RULES_SCHEMA = SceneVerdict.model_json_schema()
NO_RULES_SCHEMA["properties"]["rules"] = {"title": "Rules", "type": "array", "maxItems": 0}
NO_RULES_SCHEMA.pop("$defs", None)
CLOSEUP_SCHEMA = CloseupVerdict.model_json_schema()
MATCH_SCHEMA = ReferenceVerdict.model_json_schema()

MATCH_SYSTEM = (
    "You compare a reference image with a camera frame. Image 1 is the reference. Image 2 is the live camera "
    "frame. Decide whether what the user describes (the same person/object as in the reference) is clearly "
    "visible in image 2. Write a short 'evidence' sentence first. Set 'match' to true only if you are "
    "confident about visual similarity; this is not proof of identity. Set match to false if clearly absent "
    "and null if unsure, occluded or the instruction needs temporal evidence not available in a single frame."
)


def parse_json(text: str) -> dict:
    """Parse the model's answer, tolerating text around the JSON object."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        json_block = re.search(r"\{.*\}", text, re.S)
        if not json_block:
            raise
        return json.loads(json_block.group(0))
