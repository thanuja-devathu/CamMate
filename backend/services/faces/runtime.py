"""Face sampling tied to the active camera/session established by ByteTrack."""

import asyncio
import logging
import time
from datetime import datetime
from datetime import timezone
from uuid import UUID

from app.detector import Detector
from app.video import VideoSource
from repositories.interfaces import RepositoryError
from services.history.analysis_status import AnalysisStatus, AnalysisStatusRepository
from services.faces.models import FaceRecognitionError
from services.faces.service import FaceFrameDiagnostics, FaceRecognitionService
from services.tracking.models import utc_now

log = logging.getLogger("face-runner")


class LiveFaceRunner:
    def __init__(
        self,
        source: VideoSource,
        detector: Detector,
        tracking_runner,
        service: FaceRecognitionService,
        camera_id: UUID,
        fps: float,
        analysis_repository: AnalysisStatusRepository | None = None,
    ):
        self._source = source
        self._detector = detector
        self._tracking_runner = tracking_runner
        self._service = service
        self._camera_id = camera_id
        self._interval = 1.0 / fps
        self._analysis = analysis_repository
        self._session_id: UUID | None = None
        self._session_started_at: datetime | None = None
        self._session_attempts = 0
        self._session_frames = 0
        self._pending_analysis: list[AnalysisStatus] = []
        self._terminal_analysis: AnalysisStatus | None = None
        self._start_analysis: AnalysisStatus | None = None
        self._start_analysis_persisted = False
        self._last_frame_key: tuple[int, int, int] | None = None
        self._last_analysis_at = 0.0
        self._last_error: str | None = None
        self._processed_frames = 0
        self._last_event_types: tuple[str, ...] = ()

    async def run(self) -> None:
        retry_delay = 0.25
        try:
            while True:
                try:
                    await self._poll()
                except asyncio.CancelledError:
                    raise
                except (FaceRecognitionError, RepositoryError) as error:
                    self._last_error = f"{type(error).__name__}: {error}"
                    log.exception("Face analysis failed; retrying: %s", self._last_error)
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 15.0)
                    continue
                retry_delay = 0.25
                await asyncio.sleep(0.05)
        finally:
            await self._end_session(interrupted=True)

    async def process_correlated(self, job: dict, frame, prepared: list[dict], metadata: dict) -> dict:
        """Apply stored inference to its captured session, including after upload EOF."""
        if not metadata.get("session_id"):
            return {"status": "skipped", "reason": "No captured tracking session"}
        session_id = UUID(metadata["session_id"])
        captured_at = datetime.fromtimestamp(job["captured_at"], timezone.utc)
        diagnostics = FaceFrameDiagnostics()
        events = await self._service.process_frame(
            self._camera_id, session_id, frame, captured_at, diagnostics, prepared=prepared,
            correlation_id=job["id"])
        self._processed_frames += 1
        self._last_event_types = tuple(event.event_type.value for event in events)
        self._last_error = None
        if self._analysis is not None:
            model = self._service.status()
            status = (
                "QUALITY_REJECTED" if diagnostics.quality_rejected and not diagnostics.accepted else
                "PARTIAL_COVERAGE" if diagnostics.quality_rejected or diagnostics.enrolled_profiles == 0 else
                "COMPLETED_POSITIVE" if diagnostics.matches else "COMPLETED_NEGATIVE"
            )
            await self._analysis.persist(AnalysisStatus.make(
                self._camera_id, session_id, "face_analysis", f"frame-job:{job['id']}",
                status=status, started_at=captured_at, completed_at=max(utc_now(), captured_at),
                model_name=model["model"], model_version=model["model_version"],
                frames_attempted=1, frames_processed=1,
                metadata={"coverage": "sampled_frame", "frame_id": job["id"],
                          "detected": diagnostics.detected, "quality_rejected": diagnostics.quality_rejected,
                          "accepted": diagnostics.accepted, "matches": diagnostics.matches,
                          "enrolled_profiles": diagnostics.enrolled_profiles},
            ))
        return {"status": "completed", "detected": diagnostics.detected,
                "quality_rejected": diagnostics.quality_rejected, "accepted": diagnostics.accepted,
                "matches": diagnostics.matches, "enrolled_profiles": diagnostics.enrolled_profiles}

    async def _poll(self) -> None:
        await self._flush_analysis()
        status = self._source.status()
        if not status["active"] or not status["connected"]:
            await self._end_session()
            self._last_frame_key = None
            return
        tracking = self._tracking_runner.status()
        if (
            tracking.get("state") != "tracking"
            or not tracking.get("session_id")
            or tracking.get("source_generation") != status["generation"]
            or tracking.get("connection_generation") != status["connection_generation"]
        ):
            await self._end_session()
            return
        session_id = UUID(tracking["session_id"])
        if self._session_id is not None and self._session_id != session_id:
            await self._end_session()
            self._last_frame_key = None
        self._session_id = session_id
        observation = self._detector.tracking_observation()
        if (
            observation is None
            or observation.source_generation != status["generation"]
            or observation.connection_generation != status["connection_generation"]
        ):
            return
        frame_key = (
            observation.source_generation,
            observation.connection_generation,
            observation.source_frame_number,
        )
        if frame_key == self._last_frame_key:
            return
        now = time.monotonic()
        if now - self._last_analysis_at < self._interval:
            return
        if self._session_started_at is None:
            self._session_started_at = observation.captured_at
        if self._analysis is not None and not self._start_analysis_persisted:
            if self._start_analysis is None:
                model = self._service.status()
                self._start_analysis = AnalysisStatus.make(
                    self._camera_id, session_id, "face_analysis", "started",
                    status="PARTIAL_COVERAGE", started_at=self._session_started_at,
                    completed_at=self._session_started_at, model_name=model["model"],
                    model_version=model["model_version"],
                    reason="Analysis started; final coverage is not yet established.",
                    metadata={"state": "started", "terminal": False},
                )
            await self._analysis.persist(self._start_analysis)
            self._start_analysis_persisted = True
        diagnostics = FaceFrameDiagnostics()
        self._session_attempts += 1
        try:
            if self._analysis is None:
                events = await self._service.process_frame(
                    self._camera_id, session_id, observation.frame, observation.captured_at,
                )
            else:
                events = await self._service.process_frame(
                    self._camera_id, session_id, observation.frame, observation.captured_at, diagnostics,
                )
        except FaceRecognitionError as error:
            if self._analysis is not None:
                model = self._service.status()
                self._pending_analysis.append(AnalysisStatus.make(
                    self._camera_id, session_id, "face_analysis", f"frame:{observation.source_frame_number}",
                    status="FAILED", started_at=observation.captured_at,
                    completed_at=max(utc_now(), observation.captured_at),
                    model_name=model["model"], model_version=model["model_version"],
                    frames_attempted=1, reason=type(error).__name__, metadata={"coverage": "sampled_frame"},
                ))
                self._last_frame_key = frame_key
                await self._flush_analysis()
            raise
        self._last_frame_key = frame_key
        self._last_analysis_at = now
        self._processed_frames += 1
        self._last_event_types = tuple(event.event_type.value for event in events)
        self._last_error = None
        self._session_frames += 1
        if self._analysis is not None:
            model = self._service.status()
            result_status = (
                "QUALITY_REJECTED" if diagnostics.quality_rejected and not diagnostics.accepted else
                "PARTIAL_COVERAGE" if diagnostics.quality_rejected or diagnostics.enrolled_profiles == 0 else
                "COMPLETED_POSITIVE" if diagnostics.matches else
                "COMPLETED_NEGATIVE"
            )
            self._pending_analysis.append(AnalysisStatus.make(
                self._camera_id, session_id, "face_analysis", f"frame:{observation.source_frame_number}",
                status=result_status, started_at=observation.captured_at,
                completed_at=max(utc_now(), observation.captured_at),
                model_name=model["model"], model_version=model["model_version"],
                frames_attempted=1, frames_processed=1,
                metadata={"coverage": "sampled_frame", "detected": diagnostics.detected,
                          "quality_rejected": diagnostics.quality_rejected, "accepted": diagnostics.accepted,
                          "matches": diagnostics.matches, "enrolled_profiles": diagnostics.enrolled_profiles},
            ))
            await self._flush_analysis()

    async def _flush_analysis(self) -> None:
        if self._analysis is None:
            return
        while self._pending_analysis:
            await self._analysis.persist(self._pending_analysis[0])
            self._pending_analysis.pop(0)

    async def _end_session(self, *, interrupted: bool = False) -> None:
        if self._session_id is None:
            return
        await self._flush_analysis()
        if self._analysis is not None and self._session_started_at is not None:
            if self._terminal_analysis is None:
                model = self._service.status()
                self._terminal_analysis = AnalysisStatus.make(
                    self._camera_id, self._session_id, "face_analysis", "terminal",
                    status=("INTERRUPTED" if interrupted else
                            "PARTIAL_COVERAGE" if self._session_frames else
                            "FAILED" if self._session_attempts else "SKIPPED"),
                    started_at=self._session_started_at,
                    completed_at=max(utc_now(), self._session_started_at),
                    model_name=model["model"], model_version=model["model_version"],
                    frames_attempted=self._session_attempts, frames_processed=self._session_frames,
                    reason=("Analysis stopped before the source completed." if interrupted else
                            "Face analysis sampled frames; complete interval coverage is not established."),
                    metadata={"terminal": True},
                )
            await self._analysis.persist(self._terminal_analysis)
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
            "state": "error" if self._last_error else "running",
            "camera_id": str(self._camera_id),
            "processed_frames": self._processed_frames,
            "last_event_types": list(self._last_event_types),
            "error": self._last_error,
            **self._service.status(),
        }
