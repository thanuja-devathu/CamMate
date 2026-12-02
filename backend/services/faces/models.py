"""Typed data structures shared by face services and repositories."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

import numpy as np

from services.tracking.models import utc_timestamp


class FaceRecognitionError(RuntimeError):
    """Face-model or processing operation failed."""


class FaceEnrollmentError(ValueError):
    """An enrollment image or request cannot safely produce a face profile."""


@dataclass(frozen=True)
class FaceCandidate:
    bbox: tuple[float, float, float, float]
    detection_score: float
    landmarks: np.ndarray


@dataclass(frozen=True)
class FaceQualityResult:
    accepted: bool
    reasons: tuple[str, ...]
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FaceProfile:
    face_id: UUID
    camera_id: UUID | None
    person_name: str
    embedding: bytes
    embedding_model: str
    model_version: str
    created_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "created_at", utc_timestamp(self.created_at, "created_at"))
        if not self.person_name.strip():
            raise ValueError("person_name cannot be empty")


@dataclass(frozen=True)
class FaceMatchRecord:
    match_id: UUID
    face_id: UUID
    camera_id: UUID
    session_id: UUID
    event_time: datetime
    created_at: datetime
    confidence: float
    embedding_model: str
    model_version: str
    quality: dict[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_time", utc_timestamp(self.event_time, "event_time"))
        object.__setattr__(self, "created_at", utc_timestamp(self.created_at, "created_at"))
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if not isinstance(self.quality, dict):
            raise ValueError("quality must be an object")


@dataclass(frozen=True)
class FaceHistoryItem:
    event_id: UUID
    event_type: str
    camera_id: UUID
    session_id: UUID
    event_time: datetime
    created_at: datetime
    face_id: UUID | None
    person_name: str | None
    confidence: float | None
    quality: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_time", utc_timestamp(self.event_time, "event_time"))
        object.__setattr__(self, "created_at", utc_timestamp(self.created_at, "created_at"))

    def to_api(self) -> dict[str, Any]:
        return {
            "event_id": str(self.event_id),
            "event_type": self.event_type,
            "camera_id": str(self.camera_id),
            "session_id": str(self.session_id),
            "event_time": _iso(self.event_time),
            "created_at": _iso(self.created_at),
            "face_id": str(self.face_id) if self.face_id else None,
            "person_name": self.person_name,
            "confidence": self.confidence,
            "quality": self.quality,
        }


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")
