"""Immutable records shared by tracking, occupancy, and repository adapters."""

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4


Point = tuple[float, float]
BoundingBox = tuple[float, float, float, float]


def utc_timestamp(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone")
    return value.astimezone(timezone.utc)


def _validate_point(point: Point, name: str) -> None:
    if len(point) != 2 or not all(math.isfinite(value) and 0 <= value <= 1 for value in point):
        raise ValueError(f"{name} must be a normalized (x, y) point between 0 and 1")


class CrossingDirection(str, Enum):
    NEGATIVE_TO_POSITIVE = "negative_to_positive"
    POSITIVE_TO_NEGATIVE = "positive_to_negative"


class CrossingKind(str, Enum):
    ENTERED = "entered"
    EXITED = "exited"


@dataclass(frozen=True)
class TrackIdentity:
    camera_id: UUID
    session_id: UUID
    track_id: int

    def __post_init__(self) -> None:
        if self.track_id < 1:
            raise ValueError("track_id must be a positive integer")


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: BoundingBox
    class_id: int = 0

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("detection label cannot be empty")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("detection confidence must be between 0 and 1")
        if self.class_id < 0:
            raise ValueError("class_id cannot be negative")
        if len(self.box) != 4 or not all(math.isfinite(value) for value in self.box):
            raise ValueError("detection box must contain four finite values")
        x1, y1, x2, y2 = self.box
        if x2 <= x1 or y2 <= y1:
            raise ValueError("detection box must have positive width and height")


@dataclass(frozen=True)
class TrackedObject:
    identity: TrackIdentity
    label: str
    confidence: float
    box: BoundingBox
    frame_number: int
    captured_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "captured_at", utc_timestamp(self.captured_at, "captured_at"))
        if self.frame_number < 1:
            raise ValueError("frame_number must be positive")
        if not self.label.strip():
            raise ValueError("tracked label cannot be empty")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("tracked confidence must be between 0 and 1")
        if len(self.box) != 4 or not all(math.isfinite(value) for value in self.box):
            raise ValueError("tracked box must contain four finite values")
        x1, y1, x2, y2 = self.box
        if x2 <= x1 or y2 <= y1:
            raise ValueError("tracked box must have positive width and height")

    def normalized_center(self, width: int, height: int) -> Point:
        if width < 1 or height < 1:
            raise ValueError("frame dimensions must be positive")
        x1, y1, x2, y2 = self.box
        return (
            min(1.0, max(0.0, (x1 + x2) / (2 * width))),
            min(1.0, max(0.0, (y1 + y2) / (2 * height))),
        )


@dataclass(frozen=True)
class TrackRecord:
    identity: TrackIdentity
    started_at: datetime
    last_seen: datetime
    ended_at: datetime | None = None

    def __post_init__(self) -> None:
        started = utc_timestamp(self.started_at, "started_at")
        last_seen = utc_timestamp(self.last_seen, "last_seen")
        ended = utc_timestamp(self.ended_at, "ended_at") if self.ended_at is not None else None
        object.__setattr__(self, "started_at", started)
        object.__setattr__(self, "last_seen", last_seen)
        object.__setattr__(self, "ended_at", ended)
        if last_seen < started:
            raise ValueError("last_seen cannot be before started_at")
        if ended is not None and ended < started:
            raise ValueError("ended_at cannot be before started_at")


@dataclass(frozen=True)
class ZoneDefinition:
    zone_id: UUID
    name: str
    polygon: tuple[Point, ...]
    initial_occupancy: int = 0
    loitering_seconds: float | None = None
    crowd_threshold: int | None = None
    restricted: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("zone name cannot be empty")
        if len(self.polygon) < 3:
            raise ValueError("zone polygon must contain at least three points")
        for point in self.polygon:
            _validate_point(point, "zone polygon point")
        if self.initial_occupancy < 0:
            raise ValueError("initial_occupancy cannot be negative")
        if self.loitering_seconds is not None and (
            not math.isfinite(self.loitering_seconds) or self.loitering_seconds <= 0
        ):
            raise ValueError("loitering_seconds must be positive")
        if self.crowd_threshold is not None and self.crowd_threshold < 1:
            raise ValueError("crowd_threshold must be positive")


@dataclass(frozen=True)
class CrossingLine:
    line_id: UUID
    zone_id: UUID | None
    start: Point
    end: Point
    enter_direction: CrossingDirection = CrossingDirection.NEGATIVE_TO_POSITIVE
    event_kind: CrossingKind | None = None
    name: str = ""

    def __post_init__(self) -> None:
        _validate_point(self.start, "line start")
        _validate_point(self.end, "line end")
        if self.start == self.end:
            raise ValueError("crossing line endpoints must differ")


@dataclass(frozen=True)
class OccupancySnapshot:
    occupancy_id: UUID
    camera_id: UUID
    session_id: UUID
    zone_id: UUID
    event_time: datetime
    created_at: datetime
    occupancy_count: int
    entries_count: int
    exits_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_time", utc_timestamp(self.event_time, "event_time"))
        object.__setattr__(self, "created_at", utc_timestamp(self.created_at, "created_at"))
        if min(self.occupancy_count, self.entries_count, self.exits_count) < 0:
            raise ValueError("occupancy counters cannot be negative")


@dataclass(frozen=True)
class OccupancyTrendPoint:
    camera_id: UUID
    session_id: UUID
    zone_id: UUID
    bucket_start: datetime
    sampled_at: datetime
    occupancy_count: int
    entries_count: int
    exits_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "bucket_start", utc_timestamp(self.bucket_start, "bucket_start"))
        object.__setattr__(self, "sampled_at", utc_timestamp(self.sampled_at, "sampled_at"))
        if min(self.occupancy_count, self.entries_count, self.exits_count) < 0:
            raise ValueError("occupancy trend counters cannot be negative")


@dataclass(frozen=True)
class LineCrossing:
    identity: TrackIdentity
    line: CrossingLine
    kind: CrossingKind
    event_time: datetime


@dataclass(frozen=True)
class ZoneTransition:
    identity: TrackIdentity
    zone: ZoneDefinition
    kind: str
    event_time: datetime
    duration_seconds: float | None = None
    occupancy_count: int | None = None


@dataclass(frozen=True)
class TrackingFrame:
    camera_id: UUID
    session_id: UUID
    source_frame_number: int
    captured_at: datetime
    tracks: tuple[TrackedObject, ...] = field(default_factory=tuple)
    ended_track_ids: tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "captured_at", utc_timestamp(self.captured_at, "captured_at"))
        if self.source_frame_number < 1:
            raise ValueError("source_frame_number must be positive")


def new_occupancy_id() -> UUID:
    return uuid4()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
