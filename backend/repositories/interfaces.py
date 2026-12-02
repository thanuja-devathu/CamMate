"""Repository ports used by the tracking, face, weapon, summary and history services."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Sequence
from uuid import UUID

from app.events import EventEnvelope, EventType
from services.history.models import AlertRecord, SummaryRecord
from services.history.analysis_status import AnalysisStatus
from services.tracking.models import (
    CrossingLine,
    OccupancySnapshot,
    OccupancyTrendPoint,
    TrackIdentity,
    TrackRecord,
    ZoneDefinition,
    utc_timestamp,
)


class RepositoryError(RuntimeError):
    """A repository operation failed without falling back to another datastore."""


@dataclass(frozen=True)
class EventQuery:
    camera_id: UUID | None = None
    session_id: UUID | None = None
    event_type: EventType | None = None
    event_types: tuple[EventType, ...] = ()
    start_time: datetime | None = None
    end_time: datetime | None = None
    limit: int = 50
    offset: int = 0

    def __post_init__(self):
        object.__setattr__(self, "event_types", tuple(self.event_types))
        if self.event_type is not None and self.event_types:
            raise ValueError("Specify event_type or event_types, not both")
        if not 1 <= self.limit <= 100:
            raise ValueError("Event query limit must be between 1 and 100")
        if self.offset < 0:
            raise ValueError("Event query offset cannot be negative")
        for value in (self.start_time, self.end_time):
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError("Event query timestamps must include a timezone")
        if self.start_time is not None and self.end_time is not None and self.start_time > self.end_time:
            raise ValueError("Event query start_time must not be after end_time")


class EventRepository(Protocol):
    async def persist(self, event: EventEnvelope) -> None: ...

    async def get(self, event_id: UUID, event_time: datetime | None = None) -> EventEnvelope | None: ...

    async def query(self, query: EventQuery) -> list[EventEnvelope]: ...

    async def count_by_type(
        self,
        event_types: Sequence[EventType],
        start_time: datetime,
        end_time: datetime,
        camera_id: UUID | None = None,
    ) -> dict[EventType, int]: ...


@dataclass(frozen=True)
class OccupancyQuery:
    camera_id: UUID | None = None
    zone_id: UUID | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    limit: int = 100
    offset: int = 0

    def __post_init__(self):
        if not 1 <= self.limit <= 1000:
            raise ValueError("Occupancy query limit must be between 1 and 1000")
        if self.offset < 0:
            raise ValueError("Occupancy query offset cannot be negative")
        for value in (self.start_time, self.end_time):
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError("Occupancy query timestamps must include a timezone")
        if self.start_time is not None and self.end_time is not None and self.start_time > self.end_time:
            raise ValueError("Occupancy query start_time must not be after end_time")


@dataclass(frozen=True)
class OccupancyTrendQuery:
    start_time: datetime
    end_time: datetime
    camera_id: UUID | None = None
    zone_id: UUID | None = None
    bucket_minutes: int = 15
    limit: int = 1000
    offset: int = 0

    def __post_init__(self):
        object.__setattr__(self, "start_time", utc_timestamp(self.start_time, "start_time"))
        object.__setattr__(self, "end_time", utc_timestamp(self.end_time, "end_time"))
        if self.start_time > self.end_time:
            raise ValueError("Occupancy trend start_time must not be after end_time")
        if not 1 <= self.bucket_minutes <= 1440:
            raise ValueError("Occupancy trend bucket_minutes must be between 1 and 1440")
        if not 1 <= self.limit <= 1000:
            raise ValueError("Occupancy trend limit must be between 1 and 1000")
        if self.offset < 0:
            raise ValueError("Occupancy trend offset cannot be negative")


@dataclass(frozen=True)
class TrackQuery:
    camera_id: UUID
    session_id: UUID | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    limit: int = 100
    offset: int = 0

    def __post_init__(self):
        if not 1 <= self.limit <= 1000:
            raise ValueError("Track query limit must be between 1 and 1000")
        if self.offset < 0:
            raise ValueError("Track query offset cannot be negative")
        for value in (self.start_time, self.end_time):
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError("Track query timestamps must include a timezone")
        if self.start_time is not None and self.end_time is not None and self.start_time > self.end_time:
            raise ValueError("Track query start_time must not be after end_time")


class TrackRepository(Protocol):
    async def upsert_tracks(self, tracks: Sequence[TrackRecord]) -> None: ...

    async def end_tracks(
        self,
        camera_id: UUID,
        session_id: UUID,
        track_ids: Sequence[int],
        ended_at: datetime,
    ) -> None: ...

    async def query_tracks(self, query: TrackQuery) -> list[TrackRecord]: ...

    async def get_track(self, identity: TrackIdentity) -> TrackRecord | None: ...


@dataclass(frozen=True)
class AlertQuery:
    camera_id: UUID | None = None
    status: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    limit: int = 100
    offset: int = 0

    def __post_init__(self):
        if self.status is not None and self.status not in {"open", "acknowledged", "resolved"}:
            raise ValueError("Alert query status must be open, acknowledged, or resolved")
        if not 1 <= self.limit <= 1000:
            raise ValueError("Alert query limit must be between 1 and 1000")
        if self.offset < 0:
            raise ValueError("Alert query offset cannot be negative")
        for value in (self.start_time, self.end_time):
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError("Alert query timestamps must include a timezone")
        if self.start_time is not None and self.end_time is not None and self.start_time > self.end_time:
            raise ValueError("Alert query start_time must not be after end_time")


class OccupancyRepository(Protocol):
    async def persist_snapshots(self, snapshots: Sequence[OccupancySnapshot]) -> None: ...

    async def query_snapshots(self, query: OccupancyQuery) -> list[OccupancySnapshot]: ...

    async def current_snapshots(self, camera_id: UUID | None = None) -> list[OccupancySnapshot]: ...

    async def query_trends(self, query: OccupancyTrendQuery) -> list[OccupancyTrendPoint]: ...


@dataclass(frozen=True)
class SummaryQuery:
    period_type: str
    start_time: datetime
    end_time: datetime
    camera_id: UUID | None = None
    limit: int = 100
    offset: int = 0

    def __post_init__(self):
        object.__setattr__(self, "start_time", utc_timestamp(self.start_time, "start_time"))
        object.__setattr__(self, "end_time", utc_timestamp(self.end_time, "end_time"))
        if self.period_type not in {"hourly", "daily", "weekly"}:
            raise ValueError("Summary period_type must be hourly, daily, or weekly")
        if self.start_time > self.end_time:
            raise ValueError("Summary query start_time must not be after end_time")
        if not 1 <= self.limit <= 1000:
            raise ValueError("Summary query limit must be between 1 and 1000")
        if self.offset < 0:
            raise ValueError("Summary query offset cannot be negative")


class SummaryRepository(Protocol):
    async def persist_summary(
        self,
        summary: SummaryRecord,
        events: Sequence[EventEnvelope] = (),
        analysis_statuses: Sequence[AnalysisStatus] = (),
    ) -> bool: ...

    async def query_summaries(self, query: SummaryQuery) -> list[SummaryRecord]: ...


@dataclass(frozen=True)
class RetentionCutoffs:
    activation_time: datetime
    event_cutoff: datetime
    snapshot_cutoff: datetime
    track_cutoff: datetime
    summary_cutoff: datetime
    face_cutoff: datetime | None = None

    def __post_init__(self):
        for field_name in (
            "activation_time",
            "event_cutoff",
            "snapshot_cutoff",
            "track_cutoff",
            "summary_cutoff",
            "face_cutoff",
        ):
            value = getattr(self, field_name)
            if value is None:
                value = self.summary_cutoff
            object.__setattr__(
                self,
                field_name,
                utc_timestamp(value, field_name),
            )


@dataclass(frozen=True)
class RetentionResult:
    dry_run: bool
    affected_rows: dict[str, int]


class RetentionRepository(Protocol):
    async def apply_retention(
        self,
        cutoffs: RetentionCutoffs,
        dry_run: bool,
    ) -> RetentionResult: ...


@dataclass(frozen=True)
class TrackingFrameWrite:
    camera_id: UUID
    session_id: UUID
    source_frame_number: int
    event_time: datetime
    tracks: tuple[TrackRecord, ...]
    ended_track_ids: tuple[int, ...]
    occupancy_snapshots: tuple[OccupancySnapshot, ...]
    events: tuple[EventEnvelope, ...]

    def __post_init__(self):
        object.__setattr__(self, "event_time", utc_timestamp(self.event_time, "event_time"))
        object.__setattr__(self, "tracks", tuple(self.tracks))
        object.__setattr__(self, "ended_track_ids", tuple(self.ended_track_ids))
        object.__setattr__(self, "occupancy_snapshots", tuple(self.occupancy_snapshots))
        object.__setattr__(self, "events", tuple(self.events))
        if self.source_frame_number < 1:
            raise ValueError("source_frame_number must be positive")
        if any(track.identity.camera_id != self.camera_id or track.identity.session_id != self.session_id
               for track in self.tracks):
            raise ValueError("Tracking-frame track identities must match the frame camera and session")
        if any(snapshot.camera_id != self.camera_id or snapshot.session_id != self.session_id
               for snapshot in self.occupancy_snapshots):
            raise ValueError("Tracking-frame occupancy must match the frame camera and session")
        if any(event.camera_id != self.camera_id or event.session_id != self.session_id for event in self.events):
            raise ValueError("Tracking-frame events must match the frame camera and session")
        if any(track_id < 1 for track_id in self.ended_track_ids):
            raise ValueError("ended track IDs must be positive")
        if len(set(self.ended_track_ids)) != len(self.ended_track_ids):
            raise ValueError("ended track IDs must be unique")


class TrackingFrameRepository(Protocol):
    async def persist_frame(self, frame: TrackingFrameWrite) -> None: ...


class ZoneRepository(Protocol):
    async def save_zone(self, camera_id: UUID, zone: ZoneDefinition) -> None: ...

    async def save_line(self, camera_id: UUID, line: CrossingLine) -> None: ...

    async def list_configuration(
        self,
        camera_id: UUID,
    ) -> tuple[tuple[ZoneDefinition, ...], tuple[CrossingLine, ...]]: ...


class AlertRepository(Protocol):
    async def persist_alert(self, alert: AlertRecord) -> None: ...

    async def acknowledge_alert(self, alert_id: UUID) -> bool: ...

    async def resolve_alert(
        self,
        alert_id: UUID,
        resolved_at: datetime,
    ) -> bool: ...

    async def query_alerts(self, query: AlertQuery) -> list[AlertRecord]: ...


class CameraSessionRepository(Protocol):
    async def start_session(
        self,
        camera_id: UUID,
        session_id: UUID,
        started_at: datetime,
    ) -> None: ...

    async def heartbeat(self, camera_id: UUID, session_id: UUID) -> None: ...

    async def abandon_pending(self, camera_id: UUID, session_id: UUID) -> None: ...

    async def end_session(
        self,
        camera_id: UUID,
        session_id: UUID,
        ended_at: datetime,
    ) -> None: ...
