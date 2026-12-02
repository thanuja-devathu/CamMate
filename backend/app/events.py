"""Validated event envelope shared by event producers and persistence adapters."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


class EventType(str, Enum):
    PERSON_ENTERED = "PERSON_ENTERED"
    PERSON_EXITED = "PERSON_EXITED"
    PERSON_PRESENT = "PERSON_PRESENT"
    FACE_MATCHED = "FACE_MATCHED"
    UNKNOWN_FACE = "UNKNOWN_FACE"
    WEAPON_DETECTED = "WEAPON_DETECTED"
    THREAT_DETECTED = "THREAT_DETECTED"
    LOITERING = "LOITERING"
    ZONE_VIOLATION = "ZONE_VIOLATION"
    CROWD_DETECTED = "CROWD_DETECTED"
    RULE_TRIGGERED = "RULE_TRIGGERED"
    ALERT_CREATED = "ALERT_CREATED"
    ALERT_RESOLVED = "ALERT_RESOLVED"
    SUMMARY_GENERATED = "SUMMARY_GENERATED"
    SCENE_SUMMARIZED = "SCENE_SUMMARIZED"


def _utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return value.astimezone(timezone.utc)


class EventEnvelope(BaseModel):
    """Canonical event record; event-specific schema fields remain top-level."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    event_id: UUID
    event_type: EventType
    camera_id: UUID | None
    session_id: UUID | None
    event_time: datetime = Field(
        validation_alias=AliasChoices("event_time", "timestamp"),
        serialization_alias="timestamp",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    confidence: float | None = Field(default=None, ge=0, le=1)
    snapshot_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("event_time", "created_at")
    @classmethod
    def require_utc_aware_timestamp(cls, value: datetime) -> datetime:
        return _utc_datetime(value)

    @model_validator(mode="after")
    def validate_camera_session_scope(self) -> "EventEnvelope":
        summary_scope = self.event_type in {EventType.SUMMARY_GENERATED, EventType.SCENE_SUMMARIZED}
        if not summary_scope and (self.camera_id is None) != (self.session_id is None):
            raise ValueError("camera_id and session_id must both be present or both be absent")
        if self.camera_id is None and "legacy" not in self.metadata and not summary_scope:
            raise ValueError("camera_id and session_id are required for non-legacy events")
        return self

    def to_api(self) -> dict[str, Any]:
        """Serialize the wire contract without the persistence-only created_at."""
        return self.model_dump(
            by_alias=True,
            exclude={"created_at"},
            mode="json",
        )
