"""Session-scoped evidence about the execution of analysis components."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol
from uuid import UUID, NAMESPACE_URL, uuid5

from services.tracking.models import utc_timestamp

Component = Literal["person_detection", "tracking", "face_analysis", "weapon_analysis", "summary_generation"]
Status = Literal[
    "COMPLETED_POSITIVE", "COMPLETED_NEGATIVE", "SKIPPED", "MODEL_UNAVAILABLE",
    "TIMEOUT", "INVALID_RESPONSE", "QUALITY_REJECTED", "PARTIAL_COVERAGE", "FAILED", "INTERRUPTED",
]


class AnalysisStatusRepository(Protocol):
    async def persist(self, record: "AnalysisStatus") -> None: ...

    async def query(
        self, start_time: datetime, end_time: datetime, camera_id: UUID | None = None,
        session_id: UUID | None = None, limit: int = 1000,
    ) -> list["AnalysisStatus"]: ...


@dataclass(frozen=True)
class AnalysisStatus:
    analysis_status_id: UUID
    camera_id: UUID
    session_id: UUID
    component: Component
    status: Status
    started_at: datetime
    completed_at: datetime
    model_name: str | None = None
    model_version: str | None = None
    frames_attempted: int = 0
    frames_processed: int = 0
    reason: str | None = None
    metadata: dict = field(default_factory=dict)
    created_at: datetime | None = None

    def __post_init__(self):
        object.__setattr__(self, "started_at", utc_timestamp(self.started_at, "started_at"))
        object.__setattr__(self, "completed_at", utc_timestamp(self.completed_at, "completed_at"))
        if self.created_at is not None:
            object.__setattr__(self, "created_at", utc_timestamp(self.created_at, "created_at"))
        if self.completed_at < self.started_at or not 0 <= self.frames_processed <= self.frames_attempted:
            raise ValueError("Invalid analysis status time or frame counts.")

    @classmethod
    def make(cls, camera_id: UUID, session_id: UUID, component: Component, key: str, **values):
        identifier = uuid5(NAMESPACE_URL, f"cammate-analysis:{camera_id}:{session_id}:{component}:{key}")
        return cls(identifier, camera_id, session_id, component, **values)

    def to_fact(self) -> dict:
        return {
            "analysis_status_id": str(self.analysis_status_id),
            "camera_id": str(self.camera_id),
            "session_id": str(self.session_id),
            "component": self.component,
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "model_name": self.model_name,
            "model_version": self.model_version,
            "frames_attempted": self.frames_attempted,
            "frames_processed": self.frames_processed,
            "reason": self.reason,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
