"""Detector-independent weapon events and optional persistent alerts."""

import asyncio
import importlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol, Sequence
from uuid import UUID, uuid4

import numpy as np

from app.events import EventEnvelope, EventType
from services.events.service import EventService
from services.history.models import AlertRecord
from services.tracking.models import utc_timestamp


class WeaponDetectionError(RuntimeError):
    """The configured weapon detector or its output is invalid."""


class WeaponAnalysisTimeout(WeaponDetectionError):
    """A weapon-analysis request timed out."""


class WeaponModelUnavailable(WeaponDetectionError):
    """The configured weapon-analysis model is unavailable."""


class WeaponInvalidResponse(WeaponDetectionError):
    """The weapon analyzer returned an invalid response."""


@dataclass(frozen=True)
class WeaponDetection:
    weapon_class: str
    confidence: float
    box: tuple[float, float, float, float]


class WeaponDetector(Protocol):
    model_name: str
    model_version: str

    def detect(self, frame: np.ndarray) -> Sequence[WeaponDetection]: ...


class WeaponEventRepository(Protocol):
    async def persist_weapon_event(
        self, event: EventEnvelope, alert: AlertRecord | None
    ) -> None: ...


def load_detector(factory_path: str) -> WeaponDetector:
    module_name, separator, factory_name = factory_path.partition(":")
    if not separator or not module_name or not factory_name:
        raise WeaponDetectionError("Weapon detector factory must be module:callable.")
    try:
        factory = getattr(importlib.import_module(module_name), factory_name)
    except (ImportError, AttributeError) as error:
        raise WeaponDetectionError("Unable to import the configured weapon detector factory.") from error
    if not callable(factory):
        raise WeaponDetectionError("Weapon detector factory is not callable.")
    detector = factory()
    if (
        not callable(getattr(detector, "detect", None))
        or not isinstance(getattr(detector, "model_name", None), str)
        or not detector.model_name.strip()
        or not isinstance(getattr(detector, "model_version", None), str)
        or not detector.model_version.strip()
    ):
        raise WeaponDetectionError("Weapon detector must provide detect, model_name and model_version.")
    return detector


class WeaponService:
    def __init__(
        self,
        detector: WeaponDetector,
        repository: WeaponEventRepository,
        events: EventService,
        activation_time: datetime,
        threshold: float,
        cooldown_seconds: float,
        create_alerts: bool,
    ):
        self._detector = detector
        self._repository = repository
        self._events = events
        self._activation = utc_timestamp(activation_time, "activation_time")
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Weapon threshold must be greater than zero and at most one.")
        if not math.isfinite(cooldown_seconds) or cooldown_seconds < 0:
            raise ValueError("Weapon cooldown must be non-negative.")
        if create_alerts:
            raise ValueError("Dedicated detector alerts require temporal confirmation, which is not implemented.")
        self._threshold = threshold
        self._cooldown = cooldown_seconds
        self._create_alerts = create_alerts
        self._last_event: dict[tuple[UUID, UUID], datetime] = {}
        self._last_frame: dict[tuple[UUID, UUID], int] = {}
        self._pending: dict[tuple[UUID, UUID], tuple[int, EventEnvelope, AlertRecord | None]] = {}
        self._analysis_frame: tuple[UUID, UUID, int] | None = None
        self._analysis_outcome: str | None = None
        self._lock = asyncio.Lock()

    def status(self) -> dict:
        return {
            "model_name": self._detector.model_name,
            "model_version": self._detector.model_version,
            "confidence_threshold": self._threshold,
            "alerts_enabled": self._create_alerts,
            "pending_writes": len(self._pending),
        }

    async def flush_pending(self) -> None:
        async with self._lock:
            for key in tuple(self._pending):
                await self._commit_pending(key)

    async def end_session(self, camera_id: UUID, session_id: UUID) -> None:
        key = (camera_id, session_id)
        async with self._lock:
            if key in self._pending:
                await self._commit_pending(key)
            self._last_event.pop(key, None)
            self._last_frame.pop(key, None)
            if self._analysis_frame is not None and self._analysis_frame[:2] == key:
                self._analysis_frame = None
                self._analysis_outcome = None

    def frame_analysis_status(self, camera_id: UUID, session_id: UUID, frame_number: int) -> str | None:
        return self._analysis_outcome if self._analysis_frame == (camera_id, session_id, frame_number) else None

    async def _commit_pending(self, key: tuple[UUID, UUID]) -> EventEnvelope:
        frame_number, event, alert = self._pending[key]
        await self._repository.persist_weapon_event(event, alert)
        del self._pending[key]
        self._last_event[key] = event.event_time
        self._last_frame[key] = frame_number
        await self._events.broadcast_committed(event)
        return event

    async def process_frame(
        self,
        camera_id: UUID,
        session_id: UUID,
        frame_number: int,
        frame: np.ndarray,
        captured_at: datetime,
    ) -> EventEnvelope | None:
        captured_at = utc_timestamp(captured_at, "captured_at")
        if captured_at < self._activation:
            return None
        if frame_number < 1 or frame.ndim != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
            raise WeaponDetectionError("Weapon detector received an invalid frame.")
        key = (camera_id, session_id)
        async with self._lock:
            if key in self._pending:
                await self._commit_pending(key)
            if frame_number <= self._last_frame.get(key, 0):
                return None
            previous = self._last_event.get(key)
            if previous is not None and (captured_at - previous).total_seconds() < self._cooldown:
                return None
            try:
                detections = await asyncio.to_thread(self._detector.detect, frame)
            except Exception as error:
                raise WeaponDetectionError(f"Weapon detector inference failed: {type(error).__name__}") from error
            if not isinstance(detections, (list, tuple)):
                raise WeaponDetectionError("Weapon detector must return a list or tuple of detections.")
            for detection in detections:
                self._validate_detection(detection, frame.shape[1], frame.shape[0])
            candidates = [item for item in detections if item.confidence >= self._threshold]
            self._analysis_frame = (camera_id, session_id, frame_number)
            self._analysis_outcome = "weapon_present" if candidates else "weapon_absent"
            if not candidates:
                self._last_frame[key] = frame_number
                return None
            detection = max(candidates, key=lambda item: item.confidence)
            created_at = datetime.now(timezone.utc)
            event = EventEnvelope(
                event_id=uuid4(),
                event_type=EventType.WEAPON_DETECTED,
                camera_id=camera_id,
                session_id=session_id,
                event_time=captured_at,
                created_at=created_at,
                confidence=detection.confidence,
                weapon_class=detection.weapon_class,
                bbox=list(detection.box),
                model_name=self._detector.model_name,
                model_version=self._detector.model_version,
                source_frame_number=frame_number,
                description=f"Detector reported a possible {detection.weapon_class}.",
                metadata={"source": "v2_weapon_detector", "verification": "unverified"},
            )
            self._pending[key] = (frame_number, event, None)
            return await self._commit_pending(key)

    @staticmethod
    def _validate_detection(detection: WeaponDetection, width: int, height: int) -> None:
        if not isinstance(detection, WeaponDetection):
            raise WeaponDetectionError("Weapon detector returned an invalid detection.")
        if not isinstance(detection.weapon_class, str) or not detection.weapon_class.strip():
            raise WeaponDetectionError("Weapon detector returned an empty class.")
        if not isinstance(detection.confidence, (int, float)) or not math.isfinite(detection.confidence):
            raise WeaponDetectionError("Weapon detector returned invalid confidence.")
        if not 0 <= detection.confidence <= 1:
            raise WeaponDetectionError("Weapon detector confidence must be between zero and one.")
        box = detection.box
        if (
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in box)
        ):
            raise WeaponDetectionError("Weapon detector returned an invalid bounding box.")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise WeaponDetectionError("Weapon detector bounding box is outside the frame.")
