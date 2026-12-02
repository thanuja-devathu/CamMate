"""Normalized zone and line-crossing geometry for camera-independent analytics."""

from datetime import datetime
from typing import Iterable
from uuid import UUID

from services.tracking.models import (
    CrossingDirection,
    CrossingKind,
    CrossingLine,
    LineCrossing,
    Point,
    TrackIdentity,
    TrackedObject,
    ZoneDefinition,
    ZoneTransition,
    utc_timestamp,
)

_EPSILON = 1e-10


def point_in_polygon(point: Point, polygon: tuple[Point, ...]) -> bool:
    """Return true for interior and boundary points of a normalized polygon."""
    x, y = point
    inside = False
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        if _on_segment((x1, y1), (x2, y2), point):
            return True
        if (y1 > y) != (y2 > y):
            intersection_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersection_x:
                inside = not inside
    return inside


def _orientation(start: Point, end: Point, point: Point) -> float:
    return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])


def _on_segment(start: Point, end: Point, point: Point) -> bool:
    if abs(_orientation(start, end, point)) > _EPSILON:
        return False
    return (
        min(start[0], end[0]) - _EPSILON <= point[0] <= max(start[0], end[0]) + _EPSILON
        and min(start[1], end[1]) - _EPSILON <= point[1] <= max(start[1], end[1]) + _EPSILON
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    first = _orientation(a, b, c)
    second = _orientation(a, b, d)
    third = _orientation(c, d, a)
    fourth = _orientation(c, d, b)

    if ((first > _EPSILON and second < -_EPSILON) or (first < -_EPSILON and second > _EPSILON)) and (
        (third > _EPSILON and fourth < -_EPSILON) or (third < -_EPSILON and fourth > _EPSILON)
    ):
        return True
    return (
        (abs(first) <= _EPSILON and _on_segment(a, b, c))
        or (abs(second) <= _EPSILON and _on_segment(a, b, d))
        or (abs(third) <= _EPSILON and _on_segment(c, d, a))
        or (abs(fourth) <= _EPSILON and _on_segment(c, d, b))
    )


class LineCrossingDetector:
    def __init__(self, lines: Iterable[CrossingLine] = ()):
        self._lines = tuple(lines)
        if len({line.line_id for line in self._lines}) != len(self._lines):
            raise ValueError("crossing line IDs must be unique within a session")
        self._positions: dict[tuple[TrackIdentity, UUID], tuple[Point, int]] = {}

    def observe(
        self,
        identity: TrackIdentity,
        point: Point,
        event_time: datetime,
    ) -> tuple[LineCrossing, ...]:
        event_time = utc_timestamp(event_time, "event_time")
        crossings = []
        for line in self._lines:
            key = identity, line.line_id
            previous = self._positions.get(key)
            side = _side(_orientation(line.start, line.end, point))
            if previous is not None:
                previous_point, previous_side = previous
                if (
                    side != 0
                    and previous_side != 0
                    and side != previous_side
                    and _segments_intersect(previous_point, point, line.start, line.end)
                ):
                    configured_direction_matches = (
                        previous_side < side
                    ) == (line.enter_direction is CrossingDirection.NEGATIVE_TO_POSITIVE)
                    if line.event_kind is not None:
                        if configured_direction_matches:
                            crossings.append(
                                LineCrossing(identity, line, line.event_kind, event_time)
                            )
                    else:
                        crossings.append(
                            LineCrossing(
                                identity,
                                line,
                                CrossingKind.ENTERED if configured_direction_matches else CrossingKind.EXITED,
                                event_time,
                            )
                        )
            previous_side = side if side != 0 else (previous[1] if previous is not None else 0)
            self._positions[key] = point, previous_side
        return tuple(crossings)

    def end_track(self, identity: TrackIdentity) -> None:
        for key in tuple(self._positions):
            if key[0] == identity:
                del self._positions[key]

    def end_session(self) -> None:
        self._positions.clear()


def _side(value: float) -> int:
    if value > _EPSILON:
        return 1
    if value < -_EPSILON:
        return -1
    return 0


class ZoneMonitor:
    """Tracks zone membership transitions, loitering, and crowd-threshold edges."""

    def __init__(self, zones: Iterable[ZoneDefinition]):
        self._zones = tuple(zones)
        if len({zone.zone_id for zone in self._zones}) != len(self._zones):
            raise ValueError("zone IDs must be unique within a camera session")
        self._entered_at: dict[tuple[TrackIdentity, UUID], datetime] = {}
        self._loitered: set[tuple[TrackIdentity, UUID]] = set()
        self._crowd_active: set[UUID] = set()

    def update(
        self,
        tracks: Iterable[TrackedObject],
        frame_width: int,
        frame_height: int,
        event_time: datetime,
    ) -> tuple[ZoneTransition, ...]:
        event_time = utc_timestamp(event_time, "event_time")
        tracks = tuple(tracks)
        transitions: list[ZoneTransition] = []

        for track in tracks:
            center = track.normalized_center(frame_width, frame_height)
            for zone in self._zones:
                key = track.identity, zone.zone_id
                inside = point_in_polygon(center, zone.polygon)
                entered_at = self._entered_at.get(key)
                if inside and entered_at is None:
                    self._entered_at[key] = event_time
                    entered_at = event_time
                    if zone.restricted:
                        transitions.append(
                            ZoneTransition(track.identity, zone, "zone_violation", event_time)
                        )
                elif not inside and entered_at is not None:
                    self._entered_at.pop(key, None)
                    self._loitered.discard(key)
                    entered_at = None

                if inside:
                    if zone.loitering_seconds is not None and key not in self._loitered:
                        duration = max(0.0, (event_time - entered_at).total_seconds())
                        if duration >= zone.loitering_seconds:
                            self._loitered.add(key)
                            transitions.append(
                                ZoneTransition(track.identity, zone, "loitering", event_time, duration)
                            )

        zone_counts = {zone.zone_id: 0 for zone in self._zones}
        for _, zone_id in self._entered_at:
            zone_counts[zone_id] += 1
        for zone in self._zones:
            threshold = zone.crowd_threshold
            count = zone_counts[zone.zone_id]
            if threshold is not None and count >= threshold and zone.zone_id not in self._crowd_active:
                self._crowd_active.add(zone.zone_id)
                transitions.append(
                    ZoneTransition(
                        identity=next(track.identity for track in tracks if (track.identity, zone.zone_id) in self._entered_at),
                        zone=zone,
                        kind="crowd_detected",
                        event_time=event_time,
                        occupancy_count=count,
                    )
                )
            elif threshold is not None and count < threshold:
                self._crowd_active.discard(zone.zone_id)
        return tuple(transitions)

    def active_counts(self) -> dict[UUID, int]:
        counts = {zone.zone_id: 0 for zone in self._zones}
        for _, zone_id in self._entered_at:
            counts[zone_id] += 1
        return counts

    def end_track(self, identity: TrackIdentity) -> None:
        affected_zones = set()
        for key in tuple(self._entered_at):
            if key[0] == identity:
                self._entered_at.pop(key, None)
                self._loitered.discard(key)
                affected_zones.add(key[1])
        zone_counts = {zone_id: 0 for zone_id in affected_zones}
        for _, zone_id in self._entered_at:
            if zone_id in zone_counts:
                zone_counts[zone_id] += 1
        for zone in self._zones:
            if zone.zone_id in affected_zones and zone.crowd_threshold is not None:
                if zone_counts[zone.zone_id] < zone.crowd_threshold:
                    self._crowd_active.discard(zone.zone_id)

    def end_session(self) -> None:
        self._entered_at.clear()
        self._loitered.clear()
        self._crowd_active.clear()

