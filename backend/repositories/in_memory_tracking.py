"""Volatile repository adapters for opt-in tracking when PostgreSQL is unavailable."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Sequence
from uuid import UUID

from app.events import EventEnvelope, EventType
from repositories.interfaces import (
    AlertQuery,
    SummaryQuery,
    SummaryRepository,
    TrackingFrameRepository,
    TrackingFrameWrite,
    TrackQuery,
    RetentionCutoffs,
    RetentionRepository,
    RetentionResult,
    EventQuery,
    OccupancyQuery,
    OccupancyTrendQuery,
    RepositoryError,
)
from services.history.models import AlertRecord, SummaryRecord
from services.tracking.models import (
    OccupancySnapshot,
    OccupancyTrendPoint,
    TrackIdentity,
    TrackRecord,
    utc_timestamp,
)
from repositories.tracking_frames import tracking_frame_fingerprint


class InMemoryTrackingRepositories(TrackingFrameRepository, SummaryRepository, RetentionRepository):
    """In-memory repositories for tests; data is lost on exit. The application uses the PostgreSQL repositories."""

    def __init__(self, activation_time: datetime):
        self._activation_time = utc_timestamp(activation_time, "activation_time")
        self._events: dict[UUID, EventEnvelope] = {}
        self._tracks: dict[TrackIdentity, TrackRecord] = {}
        self._occupancy: dict[UUID, OccupancySnapshot] = {}
        self._sessions: dict[tuple[UUID, UUID], tuple[datetime, datetime | None]] = {}
        self._frame_hashes: dict[tuple[UUID, UUID, int], str] = {}
        self._frame_times: dict[tuple[UUID, UUID, int], datetime] = {}
        self._alerts: dict[UUID, AlertRecord] = {}
        self._summaries: dict[UUID, SummaryRecord] = {}

    async def persist(self, event: EventEnvelope) -> None:
        if event.event_time < self._activation_time:
            raise RepositoryError("Event is before the configured activation time.")
        previous = self._events.get(event.event_id)
        if previous is not None and previous != event:
            raise RepositoryError("Event ID was replayed with different event data.")
        self._events[event.event_id] = event

    async def get(self, event_id: UUID, event_time: datetime | None = None) -> EventEnvelope | None:
        event = self._events.get(event_id)
        if event is None or event.event_time < self._activation_time:
            return None
        if event_time is not None and utc_timestamp(event_time, "event_time") != event.event_time:
            return None
        return event

    async def query(self, query: EventQuery) -> list[EventEnvelope]:
        events = [
            event for event in self._events.values()
            if event.event_time >= self._activation_time
            and (query.camera_id is None or event.camera_id == query.camera_id)
            and (query.session_id is None or event.session_id == query.session_id)
            and (query.event_type is None or event.event_type is query.event_type)
            and (not query.event_types or event.event_type in query.event_types)
            and (query.start_time is None or event.event_time >= max(query.start_time, self._activation_time))
            and (query.end_time is None or event.event_time <= query.end_time)
        ]
        events.sort(key=lambda event: (event.event_time, str(event.event_id)), reverse=True)
        return events[query.offset:query.offset + query.limit]

    async def count_by_type(
        self,
        event_types: Sequence[EventType],
        start_time: datetime,
        end_time: datetime,
        camera_id: UUID | None = None,
    ) -> dict[EventType, int]:
        start_time = max(utc_timestamp(start_time, "start_time"), self._activation_time)
        end_time = utc_timestamp(end_time, "end_time")
        counts = {event_type: 0 for event_type in event_types}
        for event in self._events.values():
            if (
                start_time <= event.event_time <= end_time
                and event.event_type in counts
                and (camera_id is None or event.camera_id == camera_id)
            ):
                counts[event.event_type] += 1
        return counts

    async def upsert_tracks(self, tracks: Sequence[TrackRecord]) -> None:
        for track in tracks:
            if track.started_at < self._activation_time:
                raise RepositoryError("Track is before the configured activation time.")
            previous = self._tracks.get(track.identity)
            if previous is None:
                self._tracks[track.identity] = track
                continue
            if previous.ended_at is not None and track.last_seen > previous.ended_at:
                raise RepositoryError("Cannot update a track after its termination.")
            self._tracks[track.identity] = TrackRecord(
                identity=track.identity,
                started_at=min(previous.started_at, track.started_at),
                last_seen=max(previous.last_seen, track.last_seen),
                ended_at=previous.ended_at or track.ended_at,
            )

    async def end_tracks(
        self,
        camera_id: UUID,
        session_id: UUID,
        track_ids: Sequence[int],
        ended_at: datetime,
    ) -> None:
        ended_at = utc_timestamp(ended_at, "ended_at")
        if ended_at < self._activation_time:
            raise RepositoryError("Track end time is before the configured activation time.")
        for track_id in track_ids:
            identity = TrackIdentity(camera_id, session_id, track_id)
            current = self._tracks.get(identity)
            if current is not None and current.ended_at is None:
                self._tracks[identity] = replace(current, ended_at=ended_at)

    async def query_tracks(self, query: TrackQuery) -> list[TrackRecord]:
        records = [
            track for track in self._tracks.values()
            if track.started_at >= self._activation_time
            and track.identity.camera_id == query.camera_id
            and (query.session_id is None or track.identity.session_id == query.session_id)
            and (query.start_time is None or track.last_seen >= max(query.start_time, self._activation_time))
            and (query.end_time is None or track.started_at <= query.end_time)
        ]
        records.sort(key=lambda track: (track.started_at, track.identity.track_id), reverse=True)
        return records[query.offset:query.offset + query.limit]

    async def get_track(self, identity: TrackIdentity) -> TrackRecord | None:
        track = self._tracks.get(identity)
        return track if track is not None and track.started_at >= self._activation_time else None

    async def persist_snapshots(self, snapshots: Sequence[OccupancySnapshot]) -> None:
        for snapshot in snapshots:
            if snapshot.event_time < self._activation_time:
                raise RepositoryError("Occupancy record is before the configured activation time.")
            self._occupancy[snapshot.occupancy_id] = snapshot

    async def persist_frame(self, frame: TrackingFrameWrite) -> None:
        if frame.event_time < self._activation_time:
            raise RepositoryError("Tracking frame is before the configured activation time.")
        fingerprint = tracking_frame_fingerprint(frame)
        frame_key = frame.camera_id, frame.session_id, frame.source_frame_number
        previous_fingerprint = self._frame_hashes.get(frame_key)
        if previous_fingerprint is not None:
            if previous_fingerprint != fingerprint:
                raise RepositoryError("Source frame was replayed with different tracking results.")
            return

        staged_tracks = self._tracks.copy()
        for track in frame.tracks:
            if track.started_at < self._activation_time:
                raise RepositoryError("Track is before the configured activation time.")
            previous = staged_tracks.get(track.identity)
            if previous is not None and previous.ended_at is not None and track.last_seen > previous.ended_at:
                raise RepositoryError("Cannot update a track after its termination.")
            if previous is None:
                staged_tracks[track.identity] = track
            else:
                staged_tracks[track.identity] = TrackRecord(
                    identity=track.identity,
                    started_at=min(previous.started_at, track.started_at),
                    last_seen=max(previous.last_seen, track.last_seen),
                    ended_at=previous.ended_at or track.ended_at,
                )
        for track_id in frame.ended_track_ids:
            identity = TrackIdentity(frame.camera_id, frame.session_id, track_id)
            current = staged_tracks.get(identity)
            if current is not None and current.ended_at is None:
                staged_tracks[identity] = replace(current, ended_at=frame.event_time)

        staged_occupancy = self._occupancy.copy()
        for snapshot in frame.occupancy_snapshots:
            if snapshot.event_time < self._activation_time:
                raise RepositoryError("Occupancy record is before the configured activation time.")
            previous = staged_occupancy.get(snapshot.occupancy_id)
            if previous is not None and previous != snapshot:
                raise RepositoryError("Occupancy ID was replayed with different snapshot data.")
            staged_occupancy[snapshot.occupancy_id] = snapshot

        staged_events = self._events.copy()
        for event in frame.events:
            if event.event_time < self._activation_time:
                raise RepositoryError("Event is before the configured activation time.")
            previous = staged_events.get(event.event_id)
            if previous is not None and previous != event:
                raise RepositoryError("Event ID was replayed with different event data.")
            staged_events[event.event_id] = event

        self._tracks = staged_tracks
        self._occupancy = staged_occupancy
        self._events = staged_events
        self._frame_hashes[frame_key] = fingerprint
        self._frame_times[frame_key] = frame.event_time

    async def query_snapshots(self, query: OccupancyQuery) -> list[OccupancySnapshot]:
        snapshots = [
            snapshot for snapshot in self._occupancy.values()
            if snapshot.event_time >= self._activation_time
            and (query.camera_id is None or snapshot.camera_id == query.camera_id)
            and (query.zone_id is None or snapshot.zone_id == query.zone_id)
            and (query.start_time is None or snapshot.event_time >= max(query.start_time, self._activation_time))
            and (query.end_time is None or snapshot.event_time <= query.end_time)
        ]
        snapshots.sort(key=lambda item: (item.event_time, str(item.occupancy_id)), reverse=True)
        return snapshots[query.offset:query.offset + query.limit]

    async def current_snapshots(self, camera_id: UUID | None = None) -> list[OccupancySnapshot]:
        latest: dict[tuple[UUID, UUID, UUID], OccupancySnapshot] = {}
        for snapshot in self._occupancy.values():
            key = snapshot.camera_id, snapshot.session_id, snapshot.zone_id
            session = self._sessions.get((snapshot.camera_id, snapshot.session_id))
            if (
                session is None
                or session[1] is not None
                or snapshot.event_time < self._activation_time
                or (camera_id is not None and snapshot.camera_id != camera_id)
            ):
                continue
            previous = latest.get(key)
            if previous is None or (snapshot.event_time, snapshot.created_at) >= (
                previous.event_time,
                previous.created_at,
            ):
                latest[key] = snapshot
        return sorted(latest.values(), key=lambda item: (str(item.camera_id), str(item.zone_id)))

    async def query_trends(self, query: OccupancyTrendQuery) -> list[OccupancyTrendPoint]:
        origin = datetime(2000, 1, 1, tzinfo=timezone.utc)
        bucket_seconds = query.bucket_minutes * 60
        latest: dict[tuple[UUID, UUID, UUID, datetime], OccupancySnapshot] = {}
        start_time = max(query.start_time, self._activation_time)
        for snapshot in self._occupancy.values():
            if (
                snapshot.event_time < start_time
                or snapshot.event_time > query.end_time
                or (query.camera_id is not None and snapshot.camera_id != query.camera_id)
                or (query.zone_id is not None and snapshot.zone_id != query.zone_id)
            ):
                continue
            bucket_number = int((snapshot.event_time - origin).total_seconds() // bucket_seconds)
            bucket_start = origin + timedelta(seconds=bucket_number * bucket_seconds)
            key = snapshot.camera_id, snapshot.session_id, snapshot.zone_id, bucket_start
            previous = latest.get(key)
            if previous is None or (snapshot.event_time, snapshot.created_at) >= (
                previous.event_time,
                previous.created_at,
            ):
                latest[key] = snapshot

        points = []
        for key, snapshot in latest.items():
            points.append(
                OccupancyTrendPoint(
                    camera_id=snapshot.camera_id,
                    session_id=snapshot.session_id,
                    zone_id=snapshot.zone_id,
                    bucket_start=key[3],
                    sampled_at=snapshot.event_time,
                    occupancy_count=snapshot.occupancy_count,
                    entries_count=snapshot.entries_count,
                    exits_count=snapshot.exits_count,
                )
            )
        points.sort(
            key=lambda point: (
                point.bucket_start,
                str(point.camera_id),
                str(point.session_id),
                str(point.zone_id),
            ),
            reverse=True,
        )
        return points[query.offset:query.offset + query.limit]

    async def persist_alert(self, alert: AlertRecord) -> None:
        if (
            alert.event_time < self._activation_time
            or alert.event_event_time < self._activation_time
        ):
            raise RepositoryError("Alert is before the configured activation time.")
        event = self._events.get(alert.event_id)
        if event is None or event.event_time != alert.event_event_time:
            raise RepositoryError("Alert must reference a persisted event.")
        if alert.camera_id is not None and alert.camera_id != event.camera_id:
            raise RepositoryError("Alert camera_id must match its referenced event.")
        alert = replace(alert, camera_id=event.camera_id)
        previous = self._alerts.get(alert.alert_id)
        if previous is not None and previous != alert:
            raise RepositoryError("Alert ID was replayed with different alert data.")
        self._alerts[alert.alert_id] = alert

    async def resolve_alert(self, alert_id: UUID, resolved_at: datetime) -> bool:
        resolved_at = utc_timestamp(resolved_at, "resolved_at")
        if resolved_at < self._activation_time:
            raise RepositoryError("Alert resolution is before the configured activation time.")
        alert = self._alerts.get(alert_id)
        if alert is None or alert.event_time < self._activation_time:
            return False
        if alert.status == "resolved":
            return False
        self._alerts[alert_id] = replace(alert, status="resolved", resolved_at=resolved_at)
        return True

    async def query_alerts(self, query: AlertQuery) -> list[AlertRecord]:
        alerts = [
            alert
            for alert in self._alerts.values()
            if alert.event_time >= self._activation_time
            and alert.event_event_time >= self._activation_time
            and (query.camera_id is None or alert.camera_id == query.camera_id)
            and (query.status is None or alert.status == query.status)
            and (query.start_time is None or alert.event_time >= max(query.start_time, self._activation_time))
            and (query.end_time is None or alert.event_time <= query.end_time)
        ]
        alerts.sort(key=lambda alert: (alert.event_time, str(alert.alert_id)), reverse=True)
        return alerts[query.offset:query.offset + query.limit]

    async def persist_summary(self, summary: SummaryRecord, events=(), analysis_statuses=()) -> bool:
        if analysis_statuses:
            raise RepositoryError("In-memory analysis status persistence is unavailable.")
        if (
            summary.start_time < self._activation_time
            or summary.generated_at < self._activation_time
        ):
            raise RepositoryError("Summary is before the configured activation time.")
        if any(
            reference.get("event_time") is not None
            and _summary_reference_time(reference["event_time"]) < self._activation_time
            for reference in summary.source_references
        ):
            raise RepositoryError("Summary references data before the configured activation time.")
        if any(event.event_time < self._activation_time for event in events):
            raise RepositoryError("Summary event is before the configured activation time.")
        previous = self._summaries.get(summary.summary_id)
        if previous is not None:
            if previous != summary:
                raise RepositoryError("Summary ID was replayed with different summary data.")
            return False
        existing_period = next(
            (
                item
                for item in self._summaries.values()
                if (
                    item.camera_id,
                    item.period_type,
                    item.start_time,
                    item.end_time,
                )
                == (
                    summary.camera_id,
                    summary.period_type,
                    summary.start_time,
                    summary.end_time,
                )
            ),
            None,
        )
        if existing_period is not None:
            if (
                existing_period.summary_text != summary.summary_text
                or existing_period.facts != summary.facts
                or existing_period.source_references != summary.source_references
            ):
                raise RepositoryError("A different summary already exists for this period.")
            return False
        staged_events = self._events.copy()
        for event in events:
            previous_event = staged_events.get(event.event_id)
            if previous_event is not None and previous_event != event:
                raise RepositoryError("Event ID was replayed with different event data.")
            staged_events[event.event_id] = event
        self._summaries[summary.summary_id] = summary
        self._events = staged_events
        return True

    async def query_summaries(self, query: SummaryQuery) -> list[SummaryRecord]:
        start_time = max(query.start_time, self._activation_time)
        summaries = [
            summary
            for summary in self._summaries.values()
            if summary.start_time >= self._activation_time
            and summary.generated_at >= self._activation_time
            and summary.period_type == query.period_type
            and summary.start_time <= query.end_time
            and summary.end_time >= start_time
            and (query.camera_id is None or summary.camera_id == query.camera_id)
        ]
        summaries.sort(
            key=lambda summary: (summary.start_time, summary.generated_at, str(summary.summary_id)),
            reverse=True,
        )
        return summaries[query.offset:query.offset + query.limit]

    async def apply_retention(
        self,
        cutoffs: RetentionCutoffs,
        dry_run: bool,
    ) -> RetentionResult:
        if cutoffs.activation_time != self._activation_time:
            raise RepositoryError("Retention activation time does not match the repository configuration.")
        expired_alerts = {
            alert_id
            for alert_id, alert in self._alerts.items()
            if (
                self._in_window(alert.event_time, cutoffs.event_cutoff, cutoffs.activation_time)
                or self._in_window(alert.event_event_time, cutoffs.event_cutoff, cutoffs.activation_time)
            )
        }
        expired_events = {
            event_id
            for event_id, event in self._events.items()
            if self._in_window(event.event_time, cutoffs.event_cutoff, cutoffs.activation_time)
        }
        expired_snapshots = {
            occupancy_id
            for occupancy_id, snapshot in self._occupancy.items()
            if self._in_window(snapshot.event_time, cutoffs.snapshot_cutoff, cutoffs.activation_time)
        }
        expired_tracks = {
            identity
            for identity, track in self._tracks.items()
            if (
                track.started_at >= cutoffs.activation_time
                and track.ended_at is not None
                and track.ended_at < cutoffs.track_cutoff
            )
        }
        expired_frames = {
            frame_key
            for frame_key, event_time in self._frame_times.items()
            if (
                self._sessions.get(frame_key[:2], (None, None))[1] is not None
                and self._in_window(event_time, cutoffs.track_cutoff, cutoffs.activation_time)
            )
        }
        expired_summaries = {
            summary_id
            for summary_id, summary in self._summaries.items()
            if self._in_window(summary.generated_at, cutoffs.summary_cutoff, cutoffs.activation_time)
        }
        counts = {
            "alerts": len(expired_alerts),
            "alert_id_registry": len(expired_alerts),
            "events": len(expired_events),
            "event_id_registry": len(expired_events),
            "occupancy_snapshots": len(expired_snapshots),
            "tracks": len(expired_tracks),
            "tracking_frames": len(expired_frames),
            "summaries": len(expired_summaries),
            "face_matches": 0,
        }
        if not dry_run:
            for collection, expired_keys in (
                (self._alerts, expired_alerts),
                (self._events, expired_events),
                (self._occupancy, expired_snapshots),
                (self._tracks, expired_tracks),
                (self._summaries, expired_summaries),
            ):
                for key in expired_keys:
                    collection.pop(key, None)
            for frame_key in expired_frames:
                self._frame_hashes.pop(frame_key, None)
                self._frame_times.pop(frame_key, None)
        return RetentionResult(dry_run=dry_run, affected_rows=counts)

    @staticmethod
    def _in_window(value: datetime, cutoff: datetime, activation_time: datetime) -> bool:
        return activation_time <= value < cutoff

    async def start_session(self, camera_id: UUID, session_id: UUID, started_at: datetime) -> None:
        started_at = utc_timestamp(started_at, "started_at")
        if started_at < self._activation_time:
            raise RepositoryError("Camera session is before the configured activation time.")
        key = camera_id, session_id
        if key in self._sessions:
            raise RepositoryError("Camera session already exists.")
        if any(camera == camera_id and ended is None for (camera, _), (_, ended) in self._sessions.items()):
            raise RepositoryError("Camera already has an active session.")
        self._sessions[key] = started_at, None

    async def heartbeat(self, camera_id: UUID, session_id: UUID) -> None:
        session = self._sessions.get((camera_id, session_id))
        if session is None or session[1] is not None:
            raise RepositoryError("No matching active camera session.")

    async def abandon_pending(self, camera_id: UUID, session_id: UUID) -> None:
        key = camera_id, session_id
        session = self._sessions.get(key)
        if session is not None and session[1] is None:
            self._sessions[key] = session[0], max(session[0], datetime.now(timezone.utc))

    async def end_session(self, camera_id: UUID, session_id: UUID, ended_at: datetime) -> None:
        ended_at = utc_timestamp(ended_at, "ended_at")
        key = camera_id, session_id
        session = self._sessions.get(key)
        if session is None:
            raise RepositoryError("No matching camera session.")
        if ended_at < session[0]:
            raise RepositoryError("Camera-session end precedes its start.")
        if session[1] is not None and session[1] != ended_at:
            raise RepositoryError("Camera session has already ended at a different time.")
        self._sessions[key] = session[0], ended_at


def _summary_reference_time(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return utc_timestamp(value, "source_reference.event_time")
    return utc_timestamp(datetime.fromisoformat(value.replace("Z", "+00:00")), "source_reference.event_time")
