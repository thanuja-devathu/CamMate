"""Line-crossing occupancy counts and zone behavior foundations."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from services.tracking.models import (
    CrossingKind,
    LineCrossing,
    OccupancySnapshot,
    ZoneDefinition,
    ZoneTransition,
    new_occupancy_id,
    utc_now,
)


class OccupancyConfigurationError(ValueError):
    """A camera session has an invalid or conflicting occupancy configuration."""


@dataclass
class _ZoneCount:
    zone: ZoneDefinition
    occupancy_count: int
    entries_count: int = 0
    exits_count: int = 0


class OccupancyEngine:
    """Maintains non-negative counts independently for every configured zone."""

    def __init__(self, camera_id: UUID, session_id: UUID, zones: tuple[ZoneDefinition, ...]):
        if len({zone.zone_id for zone in zones}) != len(zones):
            raise OccupancyConfigurationError("zone IDs must be unique within a camera session")
        self.camera_id = camera_id
        self.session_id = session_id
        self._zones = {
            zone.zone_id: _ZoneCount(zone=zone, occupancy_count=zone.initial_occupancy)
            for zone in zones
        }
        self._persisted_state: dict[UUID, tuple[int, int, int]] = {}

    @property
    def zones(self) -> tuple[ZoneDefinition, ...]:
        return tuple(counter.zone for counter in self._zones.values())

    def baseline(self, event_time: datetime) -> tuple[OccupancySnapshot, ...]:
        snapshots = tuple(self._snapshot(zone_id, event_time) for zone_id in self._zones)
        self._persisted_state = {
            zone_id: self._state(zone_id) for zone_id in self._zones
        }
        return snapshots

    def record_crossing_event(self, crossing: LineCrossing) -> None:
        if crossing.line.zone_id is None:
            return
        counter = self._zones.get(crossing.line.zone_id)
        if counter is None:
            raise OccupancyConfigurationError(
                f"Crossing line references unconfigured zone {crossing.line.zone_id}"
            )
        if crossing.kind is CrossingKind.ENTERED:
            counter.entries_count += 1
        else:
            counter.exits_count += 1

    def record_crossing(self, crossing: LineCrossing) -> OccupancySnapshot:
        if crossing.line.zone_id is None:
            raise OccupancyConfigurationError("A persisted occupancy crossing must reference a zone.")
        counter = self._zones.get(crossing.line.zone_id)
        if counter is None:
            raise OccupancyConfigurationError(
                f"Crossing line references unconfigured zone {crossing.line.zone_id}"
            )
        if crossing.kind is CrossingKind.ENTERED:
            counter.occupancy_count += 1
            counter.entries_count += 1
        elif counter.occupancy_count > 0:
            counter.occupancy_count -= 1
            counter.exits_count += 1
        return self._snapshot(crossing.line.zone_id, crossing.event_time)

    def update_active_tracks(
        self,
        active_counts: dict[UUID, int],
        event_time: datetime,
    ) -> tuple[OccupancySnapshot, ...]:
        snapshots = []
        for zone_id, counter in self._zones.items():
            active_count = active_counts.get(zone_id, 0)
            if active_count < 0:
                raise OccupancyConfigurationError("Active track counts cannot be negative.")
            counter.occupancy_count = active_count
            state = self._state(zone_id)
            if self._persisted_state.get(zone_id) != state:
                snapshots.append(self._snapshot(zone_id, event_time))
                self._persisted_state[zone_id] = state
        unknown_zones = set(active_counts) - set(self._zones)
        if unknown_zones:
            raise OccupancyConfigurationError(
                f"Active tracks reference unconfigured zone {next(iter(unknown_zones))}."
            )
        return tuple(snapshots)

    def counts(self, zone_id: UUID) -> tuple[int, int, int]:
        if zone_id not in self._zones:
            raise OccupancyConfigurationError(f"Unknown occupancy zone {zone_id}.")
        counter = self._zones[zone_id]
        return counter.occupancy_count, counter.entries_count, counter.exits_count

    def current(self, event_time: datetime) -> tuple[OccupancySnapshot, ...]:
        return tuple(self._snapshot(zone_id, event_time) for zone_id in self._zones)

    def _snapshot(self, zone_id: UUID, event_time: datetime) -> OccupancySnapshot:
        counter = self._zones[zone_id]
        return OccupancySnapshot(
            occupancy_id=new_occupancy_id(),
            camera_id=self.camera_id,
            session_id=self.session_id,
            zone_id=zone_id,
            event_time=event_time,
            created_at=utc_now(),
            occupancy_count=counter.occupancy_count,
            entries_count=counter.entries_count,
            exits_count=counter.exits_count,
        )

    def _state(self, zone_id: UUID) -> tuple[int, int, int]:
        counter = self._zones[zone_id]
        return counter.occupancy_count, counter.entries_count, counter.exits_count


def transition_event_payload(transition: ZoneTransition) -> dict:
    payload = {
        "track_id": transition.identity.track_id,
        "zone_id": str(transition.zone.zone_id),
        "zone": transition.zone.name,
    }
    if transition.duration_seconds is not None:
        payload["duration_seconds"] = transition.duration_seconds
    if transition.occupancy_count is not None:
        payload["occupancy_count"] = transition.occupancy_count
    return payload
