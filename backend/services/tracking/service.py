"""Camera-session-scoped ByteTrack, occupancy, and event orchestration."""

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime
from threading import RLock
from typing import Iterable
from uuid import UUID, uuid4

import numpy as np

from app.events import EventEnvelope, EventType
from repositories.interfaces import (
    CameraSessionRepository,
    OccupancyRepository,
    RepositoryError,
    TrackingFrameRepository,
    TrackingFrameWrite,
    TrackRepository,
)
from services.events.service import EventService
from services.tracking.bytetrack import ByteTrackConfig, ByteTrackTracker
from services.tracking.geometry import LineCrossingDetector, ZoneMonitor
from services.tracking.models import (
    CrossingKind,
    CrossingLine,
    Detection,
    OccupancySnapshot,
    TrackIdentity,
    TrackRecord,
    TrackingFrame,
    TrackedObject,
    ZoneDefinition,
    utc_timestamp,
    utc_now,
)
from services.tracking.occupancy import OccupancyEngine, transition_event_payload


class TrackingSessionError(RuntimeError):
    """A tracking session could not be started, updated, or ended safely."""


class TrackingStartRolledBack(RepositoryError):
    """The failed session start was compensated and requires a fresh session ID."""


@dataclass(frozen=True)
class TrackingResult:
    frame: TrackingFrame
    occupancy_snapshots: tuple[OccupancySnapshot, ...]
    events: tuple[EventEnvelope, ...]


@dataclass
class _TrackingSession:
    camera_id: UUID
    session_id: UUID
    zones: tuple[ZoneDefinition, ...]
    tracker: ByteTrackTracker
    crossing_detector: LineCrossingDetector
    zone_monitor: ZoneMonitor
    occupancy: OccupancyEngine
    track_records: dict[int, TrackRecord] = field(default_factory=dict)
    last_source_frame_number: int = 0
    last_event_time: datetime | None = None
    pending_write: TrackingFrameWrite | None = None
    pending_result: TrackingResult | None = None
    last_result: TrackingResult | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class TrackingService:
    """Tracking entry point; callers provide stable camera/session IDs."""

    def __init__(
        self,
        track_repository: TrackRepository,
        occupancy_repository: OccupancyRepository,
        camera_session_repository: CameraSessionRepository,
        event_service: EventService,
        activation_time: datetime,
        tracker_config: ByteTrackConfig | None = None,
        frame_repository: TrackingFrameRepository | None = None,
    ):
        self._tracks = track_repository
        self._occupancy = occupancy_repository
        self._camera_sessions = camera_session_repository
        self._events = event_service
        self._activation_time = utc_timestamp(activation_time, "activation_time")
        self._tracker_config = tracker_config
        self._frame_repository = frame_repository
        self._sessions: dict[tuple[UUID, UUID], _TrackingSession] = {}
        self._starting: set[tuple[UUID, UUID]] = set()
        self._lock = RLock()

    async def start_session(
        self,
        camera_id: UUID,
        session_id: UUID,
        zones: Iterable[ZoneDefinition],
        lines: Iterable[CrossingLine],
        started_at: datetime,
    ) -> tuple[OccupancySnapshot, ...]:
        started_at = utc_timestamp(started_at, "started_at")
        self._ensure_after_activation(started_at)
        zones, lines = tuple(zones), tuple(lines)
        zone_ids = {zone.zone_id for zone in zones}
        if len(zone_ids) != len(zones):
            raise TrackingSessionError("Zone IDs must be unique within a camera session.")
        if len({line.line_id for line in lines}) != len(lines):
            raise TrackingSessionError("Crossing-line IDs must be unique within a camera session.")
        if any(line.zone_id is not None and line.zone_id not in zone_ids for line in lines):
            raise TrackingSessionError("Every crossing line must reference a zone in this camera session.")

        key = camera_id, session_id
        with self._lock:
            if key in self._sessions or key in self._starting:
                raise TrackingSessionError("Camera session is already active.")

        occupancy_engine = OccupancyEngine(camera_id, session_id, zones)
        baseline = occupancy_engine.baseline(started_at)
        session = _TrackingSession(
            camera_id=camera_id,
            session_id=session_id,
            zones=zones,
            tracker=ByteTrackTracker(camera_id, session_id, self._tracker_config),
            crossing_detector=LineCrossingDetector(lines),
            zone_monitor=ZoneMonitor(zones),
            occupancy=occupancy_engine,
            last_event_time=started_at,
        )
        with self._lock:
            if key in self._sessions or key in self._starting:
                raise TrackingSessionError("Camera session was started concurrently.")
            self._starting.add(key)
        try:
            await self._camera_sessions.start_session(camera_id, session_id, started_at)
            try:
                await self._occupancy.persist_snapshots(baseline)
            except RepositoryError as error:
                try:
                    await self._camera_sessions.end_session(camera_id, session_id, started_at)
                except RepositoryError as cleanup_error:
                    raise TrackingSessionError(
                        "Could not persist the occupancy baseline or close the new camera session."
                    ) from cleanup_error
                raise TrackingStartRolledBack("Could not persist the occupancy baseline.") from error
            with self._lock:
                self._sessions[key] = session
        finally:
            with self._lock:
                self._starting.discard(key)
        return baseline

    async def process_frame(
        self,
        camera_id: UUID,
        session_id: UUID,
        source_frame_number: int,
        frame: np.ndarray,
        detections: Iterable[Detection],
        captured_at: datetime,
    ) -> TrackingResult:
        captured_at = utc_timestamp(captured_at, "captured_at")
        self._ensure_after_activation(captured_at)
        session = self._get_session(camera_id, session_id)
        async with session.lock:
            if source_frame_number == session.last_source_frame_number:
                cached_result = session.pending_result or session.last_result
                if cached_result is None or cached_result.frame.captured_at != captured_at:
                    raise TrackingSessionError(
                        "Source frame numbers must increase unless retrying an identical pending frame."
                    )
                await self._commit_frame(session)
                return cached_result
            if source_frame_number < session.last_source_frame_number:
                raise TrackingSessionError("Source frame numbers must increase within a camera session.")
            if session.last_event_time is not None and captured_at < session.last_event_time:
                raise TrackingSessionError("Frame timestamps must not move backwards within a camera session.")

            if session.pending_result is not None:
                await self._commit_frame(session)
            tracked_objects, ended_track_ids, _ = session.tracker.update(detections, frame, captured_at)
            session.last_source_frame_number = source_frame_number
            session.last_event_time = captured_at
            active_ids = {track.identity.track_id for track in tracked_objects}
            current_records = []
            new_tracks: dict[int, TrackedObject] = {}
            for tracked in tracked_objects:
                previous = session.track_records.get(tracked.identity.track_id)
                record = TrackRecord(
                    identity=tracked.identity,
                    started_at=previous.started_at if previous is not None else captured_at,
                    last_seen=captured_at,
                )
                session.track_records[tracked.identity.track_id] = record
                current_records.append(record)
                if previous is None:
                    new_tracks[tracked.identity.track_id] = tracked

            ended_ids = tuple(
                track_id
                for track_id in ended_track_ids
                if track_id not in active_ids and track_id in session.track_records
                and session.track_records[track_id].ended_at is None
            )
            for track_id in ended_ids:
                prior = session.track_records[track_id]
                session.track_records[track_id] = replace(prior, ended_at=captured_at)
                session.zone_monitor.end_track(TrackIdentity(camera_id, session_id, track_id))
                session.crossing_detector.end_track(TrackIdentity(camera_id, session_id, track_id))

            height, width = frame.shape[:2]
            crossings = []
            for tracked in tracked_objects:
                point = tracked.normalized_center(width, height)
                for crossing in session.crossing_detector.observe(tracked.identity, point, captured_at):
                    session.occupancy.record_crossing_event(crossing)
                    crossings.append(crossing)

            transitions = session.zone_monitor.update(
                tracked_objects,
                width,
                height,
                captured_at,
            )
            occupancy_snapshots = session.occupancy.update_active_tracks(
                session.zone_monitor.active_counts(),
                captured_at,
            )
            events: list[EventEnvelope] = [
                self._event(
                    EventType.PERSON_PRESENT,
                    camera_id,
                    session_id,
                    captured_at,
                    {
                        "track_id": tracked.identity.track_id,
                        "label": tracked.label,
                        "confidence": tracked.confidence,
                        "bbox": list(tracked.box),
                    },
                )
                for tracked in new_tracks.values()
            ]
            for crossing in crossings:
                event_type = (
                    EventType.PERSON_ENTERED
                    if crossing.kind is CrossingKind.ENTERED
                    else EventType.PERSON_EXITED
                )
                payload = {
                    "track_id": crossing.identity.track_id,
                    "line_id": str(crossing.line.line_id),
                    "line_name": crossing.line.name or None,
                }
                if crossing.line.zone_id is not None:
                    occupancy_count, entries_count, exits_count = session.occupancy.counts(crossing.line.zone_id)
                    payload.update(
                        {
                            "zone_id": str(crossing.line.zone_id),
                            "occupancy_count": occupancy_count,
                            "entries_count": entries_count,
                            "exits_count": exits_count,
                        }
                    )
                events.append(
                    self._event(
                        event_type,
                        camera_id,
                        session_id,
                        captured_at,
                        payload,
                    )
                )

            transition_types = {
                "zone_violation": EventType.ZONE_VIOLATION,
                "loitering": EventType.LOITERING,
                "crowd_detected": EventType.CROWD_DETECTED,
            }
            for transition in transitions:
                events.append(
                    self._event(
                        transition_types[transition.kind],
                        camera_id,
                        session_id,
                        captured_at,
                        transition_event_payload(transition),
                    )
                )

            tracking_frame = TrackingFrame(
                camera_id=camera_id,
                session_id=session_id,
                source_frame_number=source_frame_number,
                captured_at=captured_at,
                tracks=tracked_objects,
                ended_track_ids=ended_ids,
            )
            result = TrackingResult(tracking_frame, tuple(occupancy_snapshots), tuple(events))
            session.pending_write = TrackingFrameWrite(
                camera_id=camera_id,
                session_id=session_id,
                source_frame_number=source_frame_number,
                event_time=captured_at,
                tracks=tuple(current_records),
                ended_track_ids=ended_ids,
                occupancy_snapshots=tuple(occupancy_snapshots),
                events=tuple(events),
            )
            session.pending_result = result
            await self._commit_frame(session)
            return result

    async def heartbeat(self, camera_id: UUID, session_id: UUID) -> None:
        self._get_session(camera_id, session_id)
        await self._camera_sessions.heartbeat(camera_id, session_id)

    async def abandon_pending(self, camera_id: UUID, session_id: UUID) -> None:
        await self._camera_sessions.abandon_pending(camera_id, session_id)

    async def end_session(
        self,
        camera_id: UUID,
        session_id: UUID,
        ended_at: datetime,
    ) -> None:
        ended_at = utc_timestamp(ended_at, "ended_at")
        self._ensure_after_activation(ended_at)
        key = camera_id, session_id
        with self._lock:
            session = self._sessions.get(key)
        if session is None:
            raise TrackingSessionError("No matching active camera session.")

        async with session.lock:
            if session.last_event_time is not None and ended_at < session.last_event_time:
                raise TrackingSessionError("Session end time cannot be before its latest frame.")
            if session.pending_result is not None:
                await self._commit_frame(session)
            open_ids = tuple(
                track_id
                for track_id, record in session.track_records.items()
                if record.ended_at is None
            )
            if open_ids:
                await self._tracks.end_tracks(camera_id, session_id, open_ids, ended_at)
                for track_id in open_ids:
                    session.track_records[track_id] = replace(
                        session.track_records[track_id],
                        ended_at=ended_at,
                    )
            await self._camera_sessions.end_session(camera_id, session_id, ended_at)
            session.tracker.reset()
            session.crossing_detector.end_session()
            session.zone_monitor.end_session()
            with self._lock:
                self._sessions.pop(key, None)

    async def _commit_frame(self, session: _TrackingSession) -> None:
        result = session.pending_result
        if result is None:
            return
        frame_write = session.pending_write
        if frame_write is None:
            raise TrackingSessionError("Pending tracking frame has no persistence payload.")
        if self._frame_repository is None:
            await self._tracks.upsert_tracks(frame_write.tracks)
            if frame_write.ended_track_ids:
                await self._tracks.end_tracks(
                    session.camera_id,
                    session.session_id,
                    frame_write.ended_track_ids,
                    frame_write.event_time,
                )
            await self._occupancy.persist_snapshots(frame_write.occupancy_snapshots)
            for event in result.events:
                await self._events.publish(event)
        else:
            await self._frame_repository.persist_frame(frame_write)
            for event in result.events:
                await self._events.broadcast_committed(event)
        session.last_result = result
        session.pending_result = None
        session.pending_write = None

    def active_sessions(self) -> tuple[tuple[UUID, UUID], ...]:
        with self._lock:
            return tuple(self._sessions)

    def _get_session(self, camera_id: UUID, session_id: UUID) -> _TrackingSession:
        with self._lock:
            session = self._sessions.get((camera_id, session_id))
        if session is None:
            raise TrackingSessionError("No matching active camera session.")
        return session

    def _ensure_after_activation(self, event_time: datetime) -> None:
        if event_time < self._activation_time:
            raise TrackingSessionError("Tracking data is before the configured activation time.")

    @staticmethod
    def _event(
        event_type: EventType,
        camera_id: UUID,
        session_id: UUID,
        event_time: datetime,
        payload: dict,
    ) -> EventEnvelope:
        return EventEnvelope(
            event_id=uuid4(),
            event_type=event_type,
            camera_id=camera_id,
            session_id=session_id,
            event_time=event_time,
            created_at=utc_now(),
            metadata={"source": "bytetrack_occupancy"},
            **payload,
        )
