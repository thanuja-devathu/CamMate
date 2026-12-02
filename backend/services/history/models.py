"""Structured alert history records."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from services.tracking.models import utc_timestamp


@dataclass(frozen=True)
class AlertRecord:
    alert_id: UUID
    event_time: datetime
    created_at: datetime
    resolved_at: datetime | None
    rule_id: UUID | None
    event_id: UUID
    event_event_time: datetime
    status: str
    severity: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    camera_id: UUID | None = None
    session_id: UUID | None = None
    event_type: str | None = None
    event_description: str | None = None
    event_snapshot_path: str | None = None
    event_verification: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("event_time", "created_at", "event_event_time"):
            object.__setattr__(
                self,
                field_name,
                utc_timestamp(getattr(self, field_name), field_name),
            )
        if self.resolved_at is not None:
            object.__setattr__(self, "resolved_at", utc_timestamp(self.resolved_at, "resolved_at"))
        if self.status not in {"open", "acknowledged", "resolved"}:
            raise ValueError("alert status must be open, acknowledged, or resolved")
        if (self.status == "resolved") != (self.resolved_at is not None):
            raise ValueError("resolved alerts must have resolved_at; other statuses must not")
        if self.resolved_at is not None and self.resolved_at < self.created_at:
            raise ValueError("resolved_at cannot be before created_at")
        if not isinstance(self.metadata, dict):
            raise ValueError("alert metadata must be an object")

    def to_api(self) -> dict[str, Any]:
        return {
            "alert_id": str(self.alert_id),
            "event_time": _iso(self.event_time),
            "created_at": _iso(self.created_at),
            "resolved_at": _iso(self.resolved_at) if self.resolved_at is not None else None,
            "rule_id": str(self.rule_id) if self.rule_id is not None else None,
            "event_id": str(self.event_id),
            "event_event_time": _iso(self.event_event_time),
            "camera_id": str(self.camera_id) if self.camera_id is not None else None,
            "status": self.status,
            "severity": self.severity,
            "metadata": self.metadata,
            "session_id": str(self.session_id) if self.session_id is not None else None,
            "event_type": self.event_type,
            "description": self.event_description,
            "snapshot_path": self.event_snapshot_path,
            "verification": self.event_verification,
        }


@dataclass(frozen=True)
class SummaryRecord:
    summary_id: UUID
    camera_id: UUID | None
    period_type: str
    start_time: datetime
    end_time: datetime
    summary_text: str
    generated_at: datetime
    facts: dict[str, Any] = field(default_factory=dict)
    source_references: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("start_time", "end_time", "generated_at"):
            object.__setattr__(
                self,
                field_name,
                utc_timestamp(getattr(self, field_name), field_name),
            )
        if self.period_type not in {"hourly", "daily", "weekly"}:
            raise ValueError("summary period_type must be hourly, daily, or weekly")
        if self.start_time > self.end_time:
            raise ValueError("summary start_time must not be after end_time")
        if not isinstance(self.summary_text, str) or not self.summary_text.strip():
            raise ValueError("summary_text must not be empty")
        if not isinstance(self.facts, dict):
            raise ValueError("summary facts must be an object")
        if not isinstance(self.source_references, tuple):
            object.__setattr__(self, "source_references", tuple(self.source_references))
        if any(not isinstance(reference, dict) for reference in self.source_references):
            raise ValueError("summary source references must be objects")

    def to_api(self) -> dict[str, Any]:
        return {
            "summary_id": str(self.summary_id),
            "camera_id": str(self.camera_id) if self.camera_id is not None else None,
            "period_type": self.period_type,
            "start_time": _iso(self.start_time),
            "end_time": _iso(self.end_time),
            "summary_text": self.summary_text,
            "generated_at": _iso(self.generated_at),
            "facts": self.facts,
            "source_references": list(self.source_references),
        }


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")
