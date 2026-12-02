"""Role-specific views of events."""

from typing import Any

from app.events import EventType
from core.auth import UserRole

_FACE_TYPES = {EventType.FACE_MATCHED, EventType.UNKNOWN_FACE}
_VIEWER_TYPES = {EventType.PERSON_ENTERED, EventType.PERSON_EXITED}
_SAFE_FIELDS = ("event_id", "event_type", "camera_id", "session_id", "timestamp", "confidence")


def allowed_event_types(role: UserRole) -> tuple[EventType, ...]:
    if role is UserRole.ADMIN:
        return tuple(EventType)
    if role is UserRole.OPERATOR:
        return tuple(kind for kind in EventType if kind not in _FACE_TYPES)
    if role is UserRole.VIEWER:
        return tuple(kind for kind in EventType if kind in _VIEWER_TYPES)
    raise ValueError("Unrecognized role")


def event_view(event: dict[str, Any], role: UserRole) -> dict[str, Any] | None:
    try:
        event_type = EventType(event.get("event_type"))
    except (ValueError, TypeError):
        return None
    if event_type not in allowed_event_types(role):
        return None
    if role is UserRole.ADMIN:
        return event
    visible = {field: event[field] for field in _SAFE_FIELDS if field in event}
    if role is UserRole.OPERATOR and event_type in {EventType.WEAPON_DETECTED, EventType.THREAT_DETECTED}:
        metadata = event.get("metadata")
        verification = metadata.get("verification") if isinstance(metadata, dict) else None
        if verification in ("unverified", "confirmed"):
            visible["metadata"] = {"verification": verification}
    return visible
