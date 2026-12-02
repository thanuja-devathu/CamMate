"""Sample frames for an approved detector within the active tracking session."""

import asyncio
import logging
import time
from datetime import datetime, timezone
from uuid import UUID

from app.detector import Detector
from app.video import VideoSource
from repositories.interfaces import RepositoryError
from services.history.analysis_status import AnalysisStatus, AnalysisStatusRepository, Status
from services.tracking.models import utc_now
from services.weapons.service import (
    WeaponAnalysisTimeout, WeaponDetectionError, WeaponInvalidResponse, WeaponModelUnavailable, WeaponService,
)

log = logging.getLogger("weapons")


class LiveWeaponRunner:
    def __init__(self, source: VideoSource, detector: Detector, tracking_runner, service: WeaponService,
                 camera_id: UUID, fps: float, analysis_repository: AnalysisStatusRepository | None = None):
        self._source = source
        self._detector = detector
        self._tracking = tracking_runner
        self._service = service
        self._camera_id = camera_id
        self._interval = 1.0 / fps
        self._analysis = analysis_repository
        self._session_started_at: datetime | None = None
        self._session_attempts = 0
        self._session_frames = 0
        self._pending_analysis: list[AnalysisStatus] = []
        self._terminal_analysis: AnalysisStatus | None = None
        self._start_analysis: AnalysisStatus | None = None
        self._start_analysis_persisted = False
        self._last_frame: tuple[int, int, int] | None = None
        self._last_analysis = 0.0
        self._error: str | None = None
        self._processed = 0
        self._session_id: UUID | None = None

    async def run(self) -> None:
        try:
            while True:
                try:
                    await self._poll()
                except (WeaponDetectionError, RepositoryError) as error:
                    self._error = f"{type(error).__name__}: {error}"
                    log.exception("Weapon analysis failed: %s", self._error)
                    await asyncio.sleep(1.0)
                    continue
                await asyncio.sleep(0.05)
        finally:
            await self._end_session(interrupted=True)

    async def process_correlated(self, job: dict, frame, scene: dict, metadata: dict) -> None:
        """Reuse the common scene response; never issue a second semantic VLM request."""
        from .semantic import SemanticResult
        if not metadata.get("session_id"):
            return
        session_id = UUID(metadata["session_id"])
        captured_at = datetime.fromtimestamp(job["captured_at"], timezone.utc)
        visible = scene.get("weapon_visible")
        holding = scene.get("person_holding_weapon")
        threatening = scene.get("threatening_action_visible")
        confidence = scene.get("weapon_confidence")
        uncertainty = scene.get("weapon_uncertainty", "")
        if (visible is None or holding is None or threatening is None or confidence is None
                or not uncertainty.strip() or (not visible and (holding or threatening))
                or (threatening and not holding)):
            # Incomplete/contradictory evidence cannot become a positive or a confident absence.
            uncertainty = "Shared scene response did not establish an unambiguous weapon verdict."
        result = SemanticResult(
            analysis_executed=True, weapon_visible=visible is True,
            weapon_type=scene.get("weapon_type", "unknown"),
            person_holding_weapon=visible is True and holding is True,
            threatening_action_visible=visible is True and holding is True and threatening is True,
            confidence=confidence if confidence is not None else 0.0,
            evidence=scene.get("weapon_evidence", "")[:240], uncertainty=uncertainty[:240],
        )
        self._service.use_scene_model(scene["model_name"], scene["model_version"])
        frame_number = metadata.get("source_frame_number") or job["id"]
        await self._service.process_frame(
            self._camera_id, session_id, frame_number, frame, captured_at, result=result)
        self._processed += 1
        self._error = None
        if self._analysis is not None:
            model = self._service.status()
            outcome = self._service.frame_analysis_status(self._camera_id, session_id, frame_number)
            await self._analysis.persist(AnalysisStatus.make(
                self._camera_id, session_id, "weapon_analysis", f"frame-job:{job['id']}",
                status=("COMPLETED_POSITIVE" if outcome == "weapon_present" else
                        "COMPLETED_NEGATIVE" if outcome == "weapon_absent" else "PARTIAL_COVERAGE"),
                started_at=captured_at, completed_at=max(utc_now(), captured_at),
                model_name=model["model_name"], model_version=model["model_version"],
                frames_attempted=1, frames_processed=1,
                metadata={"coverage": "sampled_frame", "frame_id": job["id"], "shared_scene_response": True},
            ))

    async def _poll(self) -> None:
        await self._flush_analysis()
        await self._service.flush_pending()
        source = self._source.status()
        if not source["active"] or not source["connected"]:
            await self._end_session()
            self._last_frame = None
            return
        tracking = self._tracking.status()
        if (
            tracking.get("state") != "tracking"
            or not tracking.get("session_id")
            or tracking.get("source_generation") != source["generation"]
            or tracking.get("connection_generation") != source["connection_generation"]
        ):
            await self._end_session()
            return
        session_id = UUID(tracking["session_id"])
        if self._session_id is not None and self._session_id != session_id:
            await self._end_session()
            self._last_frame = None
        self._session_id = session_id
        observation = self._detector.tracking_observation()
        if (
            observation is None
            or observation.source_generation != source["generation"]
            or observation.connection_generation != source["connection_generation"]
        ):
            return
        frame_key = (observation.source_generation, observation.connection_generation, observation.source_frame_number)
        if frame_key == self._last_frame or time.monotonic() - self._last_analysis < self._interval:
            return
        if self._session_started_at is None:
            self._session_started_at = observation.captured_at
        if self._analysis is not None and not self._start_analysis_persisted:
            if self._start_analysis is None:
                model = self._service.status()
                self._start_analysis = AnalysisStatus.make(
                    self._camera_id, session_id, "weapon_analysis", "started",
                    status="PARTIAL_COVERAGE", started_at=self._session_started_at,
                    completed_at=self._session_started_at, model_name=model["model_name"],
                    model_version=model["model_version"],
                    reason="Analysis started; final coverage is not yet established.",
                    metadata={"state": "started", "terminal": False},
                )
            await self._analysis.persist(self._start_analysis)
            self._start_analysis_persisted = True
        try:
            await self._service.process_frame(
                self._camera_id, session_id, observation.source_frame_number,
                observation.frame, observation.captured_at,
            )
        except WeaponDetectionError as error:
            self._session_attempts += 1
            self._last_frame = frame_key
            self._last_analysis = time.monotonic()
            if self._analysis is not None:
                failure: Status = (
                    "TIMEOUT" if isinstance(error, WeaponAnalysisTimeout) else
                    "MODEL_UNAVAILABLE" if isinstance(error, WeaponModelUnavailable) else
                    "INVALID_RESPONSE" if isinstance(error, WeaponInvalidResponse) else "FAILED"
                )
                self._pending_analysis.append(self._record(
                    session_id, observation, failure, processed=0, reason=type(error).__name__,
                ))
                await self._flush_analysis()
            raise
        self._last_frame = frame_key
        self._last_analysis = time.monotonic()
        self._processed += 1
        self._error = None
        outcome = (
            self._service.frame_analysis_status(self._camera_id, session_id, observation.source_frame_number)
            if self._analysis is not None else None
        )
        if outcome is not None:
            self._session_attempts += 1
            self._session_frames += 1
            if self._analysis is not None:
                result: Status = (
                    "COMPLETED_POSITIVE" if outcome == "weapon_present" else
                    "COMPLETED_NEGATIVE" if outcome == "weapon_absent" else "PARTIAL_COVERAGE"
                )
                self._pending_analysis.append(self._record(session_id, observation, result, processed=1))
                await self._flush_analysis()

    def _record(self, session_id, observation, status: Status, processed: int, reason: str | None = None):
        model = self._service.status()
        return AnalysisStatus.make(
            self._camera_id, session_id, "weapon_analysis", f"frame:{observation.source_frame_number}",
            status=status, started_at=observation.captured_at,
            completed_at=max(utc_now(), observation.captured_at),
            model_name=model["model_name"], model_version=model["model_version"],
            frames_attempted=1, frames_processed=processed, reason=reason,
            metadata={"coverage": "sampled_frame"},
        )

    async def _flush_analysis(self) -> None:
        if self._analysis is None:
            return
        while self._pending_analysis:
            await self._analysis.persist(self._pending_analysis[0])
            self._pending_analysis.pop(0)

    async def _end_session(self, *, interrupted: bool = False) -> None:
        if self._session_id is not None:
            await self._flush_analysis()
            if self._analysis is not None and self._session_started_at is not None:
                if self._terminal_analysis is None:
                    model = self._service.status()
                    self._terminal_analysis = AnalysisStatus.make(
                        self._camera_id, self._session_id, "weapon_analysis", "terminal",
                        status=("INTERRUPTED" if interrupted else
                                "PARTIAL_COVERAGE" if self._session_frames else
                                "FAILED" if self._session_attempts else "SKIPPED"),
                        started_at=self._session_started_at,
                        completed_at=max(utc_now(), self._session_started_at),
                        model_name=model["model_name"], model_version=model["model_version"],
                        frames_attempted=self._session_attempts, frames_processed=self._session_frames,
                        reason=("Analysis stopped before the source completed." if interrupted else
                                "Weapon analysis sampled frames; complete interval coverage is not established."),
                        metadata={"terminal": True},
                    )
                await self._analysis.persist(self._terminal_analysis)
            await self._service.end_session(self._camera_id, self._session_id)
            self._session_id = None
            self._session_started_at = None
            self._session_attempts = 0
            self._session_frames = 0
            self._terminal_analysis = None
            self._start_analysis = None
            self._start_analysis_persisted = False

    def status(self) -> dict:
        return {
            "enabled": True,
            "state": "error" if self._error else "running",
            "camera_id": str(self._camera_id),
            "processed_frames": self._processed,
            "error": self._error,
            **self._service.status(),
        }
