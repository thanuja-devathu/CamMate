"""Connect YOLO observations from the active video source to camera-scoped tracking."""

import asyncio
import logging
import time
from datetime import datetime
from typing import Protocol, Sequence
from uuid import UUID, uuid4

from app.detector import Detector
from app.video import VideoSource
from repositories.interfaces import RepositoryError
from services.history.analysis_status import AnalysisStatus, AnalysisStatusRepository, Component
from services.tracking.bytetrack import TrackingDependencyError
from services.tracking.config import CameraTrackingConfig, TrackingConfigError
from services.tracking.service import TrackingService, TrackingSessionError, TrackingStartRolledBack
from services.tracking.models import CrossingLine, ZoneDefinition, utc_now

log = logging.getLogger("tracking")


class CameraRegistry(Protocol):
    async def register_camera(self, camera_id: UUID, name: str, zones: Sequence[ZoneDefinition],
                              lines: Sequence[CrossingLine]) -> None: ...


class LiveTrackingRunner:
    """Polls the detector's latest result and advances one independent camera session."""

    def __init__(
        self,
        source: VideoSource,
        detector: Detector,
        service: TrackingService,
        camera: CameraTrackingConfig,
        poll_interval: float = 0.05,
        analysis_repository: AnalysisStatusRepository | None = None,
        person_model: str | None = None,
        camera_registry: CameraRegistry | None = None,
    ):
        self._source = source
        self._detector = detector
        self._service = service
        self._camera = camera
        self._poll_interval = poll_interval
        self._analysis = analysis_repository
        self._person_model = person_model
        self._registry = camera_registry
        self._pending_analysis: list[AnalysisStatus] = []
        self._terminal_analysis: list[AnalysisStatus] | None = None
        self._start_analysis: list[AnalysisStatus] | None = None
        self._start_analysis_persisted = False
        self._analysis_started_at: datetime | None = None
        self._analysis_frames = 0
        self._analysis_attempts = 0
        self._active_source_key: tuple[int, int] | None = None
        self._active_session_id = None
        self._pending_session_id = None
        self._pending_source_key: tuple[int, int] | None = None
        self._pending_started_at: datetime | None = None
        self._last_source_frame_number = 0
        self._last_captured_at: datetime | None = None
        self._last_processed_frame: tuple[int, int, int] | None = None
        self._last_heartbeat = 0.0
        self._error: str | None = None

    async def run(self) -> None:
        retry_delay = 0.25
        try:
            while True:
                try:
                    await self._poll()
                except RepositoryError as error:
                    self._error = f"{type(error).__name__}: {error}"
                    log.exception("Tracking persistence failed; retrying: %s", self._error)
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 15.0)
                    continue
                retry_delay = 0.25
                self._error = None
                await asyncio.sleep(self._poll_interval)
        except (TrackingConfigError, TrackingSessionError, TrackingDependencyError) as error:
            self._error = f"{type(error).__name__}: {error}"
            log.exception("Tracking stopped: %s", self._error)
        finally:
            try:
                await self._finish_session(utc_now(), interrupted=True)
            except (TrackingSessionError, RepositoryError) as error:
                self._error = f"{type(error).__name__}: {error}"
                log.exception("Could not close the active tracking session")

    async def _poll(self) -> None:
        await self._flush_analysis()
        status = self._source.status()
        source_key = (status["generation"], status["connection_generation"])
        if not status["active"] or not status["connected"]:
            await self._finish_session(utc_now())
            return

        if self._active_source_key is not None and self._active_source_key != source_key:
            await self._finish_session(utc_now())
        if self._pending_source_key is not None and self._pending_source_key != source_key:
            await self._finish_session(utc_now())

        if self._active_session_id is not None and time.monotonic() - self._last_heartbeat >= 5:
            await self._service.heartbeat(self._camera.camera_id, self._active_session_id)
            self._last_heartbeat = time.monotonic()

        observation = self._detector.tracking_observation()
        if (
            observation is None
            or observation.source_generation != source_key[0]
            or observation.connection_generation != source_key[1]
        ):
            return

        if self._active_session_id is None:
            zones, lines = self._camera.geometry(observation.frame.shape[1], observation.frame.shape[0])
            if self._pending_session_id is None:
                self._pending_session_id = uuid4()
                self._pending_source_key = source_key
                self._pending_started_at = observation.captured_at
            session_id = self._pending_session_id
            started_at = self._pending_started_at
            if started_at is None:
                raise TrackingSessionError("Pending camera session has no start time.")
            if self._registry is not None:  # sessions and occupancy reference these rows
                await self._registry.register_camera(self._camera.camera_id, self._camera.key, zones, lines)
            try:
                await self._service.start_session(
                    self._camera.camera_id,
                    session_id,
                    zones,
                    lines,
                    started_at,
                )
            except TrackingStartRolledBack:
                self._pending_session_id = None
                self._pending_source_key = None
                self._pending_started_at = None
                raise
            self._pending_session_id = None
            self._pending_source_key = None
            self._pending_started_at = None
            self._active_source_key = source_key
            self._active_session_id = session_id
            self._last_source_frame_number = 0
            self._last_captured_at = observation.captured_at
            self._last_processed_frame = None
            self._last_heartbeat = time.monotonic()
            self._analysis_started_at = started_at
            self._analysis_frames = 0
            self._analysis_attempts = 0
            self._terminal_analysis = None
            self._start_analysis = None
            self._start_analysis_persisted = False
            log.info(
                "Tracking started camera=%s session=%s zones=%d entry_lines=%d exit_lines=%d",
                self._camera.key,
                session_id,
                len(zones),
                len(self._camera.entry_lines),
                len(self._camera.exit_lines),
            )

        observation_key = (
            observation.source_generation,
            observation.connection_generation,
            observation.source_frame_number,
        )
        if observation_key == self._last_processed_frame:
            return
        if self._active_session_id is None:
            return
        if self._analysis is not None and not self._start_analysis_persisted:
            if self._start_analysis is None:
                self._start_analysis = [
                    AnalysisStatus.make(
                        self._camera.camera_id, self._active_session_id, component, "started",
                        status="PARTIAL_COVERAGE", started_at=self._analysis_started_at,
                        completed_at=self._analysis_started_at, model_name=model,
                        reason="Analysis started; final coverage is not yet established.",
                        metadata={"state": "started", "terminal": False},
                    )
                    for component, model in (
                        ("person_detection", self._person_model), ("tracking", "ByteTrack"),
                    )
                ]
            for record in self._start_analysis:
                await self._analysis.persist(record)
            self._start_analysis_persisted = True
        self._analysis_attempts += 1
        result = await self._service.process_frame(
            self._camera.camera_id,
            self._active_session_id,
            observation.source_frame_number,
            observation.frame,
            observation.detections,
            observation.captured_at,
        )
        self._last_source_frame_number = observation.source_frame_number
        self._last_captured_at = observation.captured_at
        self._last_processed_frame = observation_key
        self._analysis_frames += 1
        if self._analysis is not None:
            completed = max(utc_now(), observation.captured_at)
            observations: tuple[tuple[Component, bool, str | None], ...] = (
                ("person_detection", any(d.label == "person" for d in observation.detections), self._person_model),
                ("tracking", bool(result.frame.tracks), "ByteTrack"),
            )
            for component, positive, model in observations:
                self._pending_analysis.append(AnalysisStatus.make(
                    self._camera.camera_id, self._active_session_id, component,
                    f"frame:{observation.source_frame_number}",
                    status="COMPLETED_POSITIVE" if positive else "COMPLETED_NEGATIVE",
                    started_at=observation.captured_at, completed_at=completed,
                    model_name=model, frames_attempted=1, frames_processed=1,
                    metadata={"coverage": "sampled_frame"},
                ))
            await self._flush_analysis()

    async def _flush_analysis(self) -> None:
        if self._analysis is None:
            return
        while self._pending_analysis:
            await self._analysis.persist(self._pending_analysis[0])
            self._pending_analysis.pop(0)

    async def _finish_session(self, ended_at: datetime, *, interrupted: bool = False) -> None:
        if self._pending_session_id is not None:
            await self._service.abandon_pending(self._camera.camera_id, self._pending_session_id)
            self._pending_session_id = None
            self._pending_source_key = None
            self._pending_started_at = None
        if self._active_session_id is None:
            return
        await self._flush_analysis()
        if self._last_captured_at is not None and ended_at < self._last_captured_at:
            ended_at = self._last_captured_at
        session_id = self._active_session_id
        if self._analysis is not None:
            if self._analysis_started_at is None:
                raise TrackingSessionError("Active session has no analysis start time.")
            if self._terminal_analysis is None:
                components: tuple[tuple[Component, str | None], ...] = (
                    ("person_detection", self._person_model), ("tracking", "ByteTrack"),
                )
                self._terminal_analysis = [
                    AnalysisStatus.make(
                        self._camera.camera_id, session_id, component, "terminal",
                        status=("INTERRUPTED" if interrupted else
                                "PARTIAL_COVERAGE" if self._analysis_frames else
                                "FAILED" if self._analysis_attempts else "SKIPPED"),
                        started_at=self._analysis_started_at,
                        completed_at=ended_at, model_name=model,
                        frames_attempted=self._analysis_attempts, frames_processed=self._analysis_frames,
                        reason=("Analysis stopped before the source completed." if interrupted else
                                "Video was sampled; complete interval coverage is not established."),
                        metadata={"terminal": True},
                    )
                    for component, model in components
                ]
            for record in self._terminal_analysis:
                await self._analysis.persist(record)
        await self._service.end_session(self._camera.camera_id, session_id, ended_at)
        self._active_source_key = None
        self._active_session_id = None
        self._last_source_frame_number = 0
        self._last_captured_at = None
        self._last_processed_frame = None
        self._last_heartbeat = 0.0
        self._analysis_started_at = None
        self._analysis_frames = 0
        self._analysis_attempts = 0
        self._terminal_analysis = None
        self._start_analysis = None
        self._start_analysis_persisted = False

    def status(self) -> dict:
        return {
            "enabled": True,
            "state": "error" if self._error else "tracking" if self._active_session_id else "waiting",
            "camera_id": str(self._camera.camera_id),
            "session_id": str(self._active_session_id) if self._active_session_id else None,
            "source_generation": self._active_source_key[0] if self._active_source_key else None,
            "connection_generation": self._active_source_key[1] if self._active_source_key else None,
            "last_source_frame_number": self._last_source_frame_number or None,
            "error": self._error,
        }
