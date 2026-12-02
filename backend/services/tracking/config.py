"""Validated local camera-zone configuration for the opt-in tracking pipeline."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn
from uuid import NAMESPACE_URL, UUID, uuid5

from services.tracking.geometry import _segments_intersect, point_in_polygon
from services.tracking.models import (
    CrossingDirection,
    CrossingKind,
    CrossingLine,
    Point,
    ZoneDefinition,
)


class TrackingConfigError(ValueError):
    """A local tracking configuration is invalid or ambiguous."""


@dataclass(frozen=True)
class _PixelLine:
    line_id: UUID
    name: str
    zone_id: UUID | None
    start: Point
    end: Point
    direction: CrossingDirection
    crossing_kind: CrossingKind


@dataclass(frozen=True)
class _PixelZone:
    zone_id: UUID
    name: str
    polygon: tuple[Point, ...]
    loitering_seconds: float | None
    crowd_threshold: int | None
    restricted: bool


@dataclass(frozen=True)
class CameraTrackingConfig:
    key: str
    camera_id: UUID
    entry_lines: tuple[_PixelLine, ...]
    exit_lines: tuple[_PixelLine, ...]
    zones: tuple[_PixelZone, ...]

    def geometry(self, frame_width: int, frame_height: int) -> tuple[tuple[ZoneDefinition, ...], tuple[CrossingLine, ...]]:
        if frame_width < 1 or frame_height < 1:
            raise TrackingConfigError("Frame dimensions must be positive before tracking can start.")

        def normalize(point: Point) -> Point:
            x, y = point
            if x > frame_width or y > frame_height:
                raise TrackingConfigError(
                    f"Camera '{self.key}' has coordinates outside the active {frame_width}x{frame_height} frame."
                )
            return x / frame_width, y / frame_height

        zones = tuple(
            ZoneDefinition(
                zone_id=zone.zone_id,
                name=zone.name,
                polygon=tuple(normalize(point) for point in zone.polygon),
                loitering_seconds=zone.loitering_seconds,
                crowd_threshold=zone.crowd_threshold,
                restricted=zone.restricted,
            )
            for zone in self.zones
        )
        lines = tuple(
            CrossingLine(
                line_id=line.line_id,
                zone_id=line.zone_id,
                start=normalize(line.start),
                end=normalize(line.end),
                enter_direction=line.direction,
                event_kind=line.crossing_kind,
                name=line.name,
            )
            for line in (*self.entry_lines, *self.exit_lines)
        )
        return zones, lines


def load_camera_tracking_configs(path: Path) -> dict[str, CameraTrackingConfig]:
    try:
        with path.open("r", encoding="utf-8") as file:
            document = json.load(file, object_pairs_hook=_unique_object)
    except OSError as error:
        raise TrackingConfigError(f"Cannot read camera zone configuration '{path}': {error.strerror}.") from error
    except json.JSONDecodeError as error:
        raise TrackingConfigError(
            f"Camera zone configuration '{path}' is not valid JSON at line {error.lineno}, column {error.colno}."
        ) from error

    if not isinstance(document, dict) or not document:
        raise TrackingConfigError("Camera zone configuration must be a non-empty JSON object.")

    configurations = {}
    for key, raw_config in document.items():
        if not isinstance(key, str) or not key.strip():
            raise TrackingConfigError("Camera configuration keys must be non-empty strings.")
        if not isinstance(raw_config, dict):
            raise TrackingConfigError(f"Camera '{key}' configuration must be an object.")
        configurations[key] = _camera_config(key, raw_config)
    _reject_overlaps(configurations)
    return configurations


def select_camera_tracking_config(
    configurations: dict[str, CameraTrackingConfig],
    selected_key: str | None,
    require_uuid_key: bool = False,
) -> CameraTrackingConfig:
    if selected_key is None:
        if len(configurations) != 1:
            raise TrackingConfigError(
                "CAMMATE_CAMERA_ID is required when the zone file configures multiple cameras."
            )
        selected_key = next(iter(configurations))
    try:
        selected = configurations[selected_key]
    except KeyError as error:
        raise TrackingConfigError(
            f"CAMMATE_CAMERA_ID '{selected_key}' is not present in the zone configuration."
        ) from error
    if require_uuid_key:
        try:
            camera_id = UUID(selected.key)
        except ValueError as error:
            raise TrackingConfigError(
                "PostgreSQL tracking requires the camera configuration key to be its registered UUID."
            ) from error
        return CameraTrackingConfig(
            selected.key,
            camera_id,
            selected.entry_lines,
            selected.exit_lines,
            selected.zones,
        )
    return selected


def _camera_config(key: str, raw: dict[str, Any]) -> CameraTrackingConfig:
    _reject_unknown(raw, {"entry_lines", "exit_lines", "zones"}, f"camera '{key}'")
    camera_namespace = uuid5(NAMESPACE_URL, f"cammate-camera:{key}")
    zones = _parse_zones(key, camera_namespace, raw.get("zones", []))
    zones_by_name = {zone.name: zone.zone_id for zone in zones}
    default_zone_id = zones[0].zone_id if len(zones) == 1 else None
    entry_lines = _parse_lines(
        key, camera_namespace, raw.get("entry_lines", []), CrossingKind.ENTERED, "entry_lines",
        zones_by_name, default_zone_id,
    )
    exit_lines = _parse_lines(
        key, camera_namespace, raw.get("exit_lines", []), CrossingKind.EXITED, "exit_lines",
        zones_by_name, default_zone_id,
    )
    names = [line.name for line in (*entry_lines, *exit_lines)]
    if len(names) != len(set(names)):
        raise TrackingConfigError(f"Camera '{key}' has duplicate line names.")
    zone_names = [zone.name for zone in zones]
    if len(zone_names) != len(set(zone_names)):
        raise TrackingConfigError(f"Camera '{key}' has duplicate zone names.")
    return CameraTrackingConfig(key, camera_namespace, entry_lines, exit_lines, zones)


def _parse_lines(
    camera_key: str,
    namespace: UUID,
    raw: Any,
    kind: CrossingKind,
    field_name: str,
    zones_by_name: dict[str, UUID],
    default_zone_id: UUID | None,
) -> tuple[_PixelLine, ...]:
    if not isinstance(raw, list):
        raise TrackingConfigError(f"Camera '{camera_key}' {field_name} must be an array.")
    lines = []
    for index, item in enumerate(raw):
        name = f"camera '{camera_key}' {field_name}[{index}]"
        if not isinstance(item, dict):
            raise TrackingConfigError(f"{name} must be an object.")
        _reject_unknown(item, {"name", "direction", "points", "zone"}, name)
        line_name = _required_name(item.get("name"), name)
        direction_value = item.get("direction")
        directions = {
            "in_to_out": CrossingDirection.NEGATIVE_TO_POSITIVE,
            "out_to_in": CrossingDirection.POSITIVE_TO_NEGATIVE,
        }
        if direction_value not in directions:
            raise TrackingConfigError(f"{name}.direction must be 'in_to_out' or 'out_to_in'.")
        points = item.get("points")
        if not isinstance(points, list) or len(points) != 4:
            raise TrackingConfigError(f"{name}.points must contain [x1, y1, x2, y2].")
        coordinates = tuple(_coordinate(value, f"{name}.points") for value in points)
        start = coordinates[0], coordinates[1]
        end = coordinates[2], coordinates[3]
        if start == end:
            raise TrackingConfigError(f"{name} endpoints must differ.")
        zone_name = item.get("zone")
        if zone_name is not None and (not isinstance(zone_name, str) or zone_name not in zones_by_name):
            raise TrackingConfigError(f"{name}.zone must reference a zone configured for the same camera.")
        lines.append(
            _PixelLine(
                line_id=uuid5(namespace, f"{kind.value}:line:{line_name}"),
                name=line_name,
                zone_id=zones_by_name[zone_name] if zone_name is not None else default_zone_id,
                start=start,
                end=end,
                direction=directions[direction_value],
                crossing_kind=kind,
            )
        )
    return tuple(lines)


def _parse_zones(camera_key: str, namespace: UUID, raw: Any) -> tuple[_PixelZone, ...]:
    if not isinstance(raw, list):
        raise TrackingConfigError(f"Camera '{camera_key}' zones must be an array.")
    zones = []
    for index, item in enumerate(raw):
        name = f"camera '{camera_key}' zones[{index}]"
        if not isinstance(item, dict):
            raise TrackingConfigError(f"{name} must be an object.")
        _reject_unknown(
            item,
            {"name", "type", "points", "loitering_seconds", "crowd_threshold", "restricted"},
            name,
        )
        zone_name = _required_name(item.get("name"), name)
        if item.get("type") != "polygon":
            raise TrackingConfigError(f"{name}.type must be 'polygon'.")
        points = item.get("points")
        if not isinstance(points, list) or len(points) < 3:
            raise TrackingConfigError(f"{name}.points must contain at least three [x, y] points.")
        polygon = tuple(
            (_coordinate(point[0], f"{name}.points"), _coordinate(point[1], f"{name}.points"))
            if isinstance(point, list) and len(point) == 2
            else _invalid_polygon_point(name)
            for point in points
        )
        _validate_polygon(polygon, name)
        loitering = item.get("loitering_seconds")
        if loitering is not None and (
            isinstance(loitering, bool) or not isinstance(loitering, (int, float))
            or not math.isfinite(loitering) or loitering <= 0
        ):
            raise TrackingConfigError(f"{name}.loitering_seconds must be a positive number.")
        crowd_threshold = item.get("crowd_threshold")
        if crowd_threshold is not None and (
            isinstance(crowd_threshold, bool) or not isinstance(crowd_threshold, int) or crowd_threshold < 1
        ):
            raise TrackingConfigError(f"{name}.crowd_threshold must be a positive integer.")
        restricted = item.get("restricted", False)
        if not isinstance(restricted, bool):
            raise TrackingConfigError(f"{name}.restricted must be a boolean.")
        zones.append(
            _PixelZone(
                zone_id=uuid5(namespace, f"zone:{zone_name}"),
                name=zone_name,
                polygon=polygon,
                loitering_seconds=float(loitering) if loitering is not None else None,
                crowd_threshold=crowd_threshold,
                restricted=restricted,
            )
        )
    return tuple(zones)


def _reject_overlaps(configurations: dict[str, CameraTrackingConfig]) -> None:
    for key, config in configurations.items():
        lines = (*config.entry_lines, *config.exit_lines)
        for index, line in enumerate(lines):
            for other in lines[index + 1:]:
                if _segments_intersect(line.start, line.end, other.start, other.end):
                    raise TrackingConfigError(
                        f"Camera '{key}' has overlapping line definitions '{line.name}' and '{other.name}'."
                    )
        for index, zone in enumerate(config.zones):
            for other in config.zones[index + 1:]:
                if _polygons_overlap(zone.polygon, other.polygon):
                    raise TrackingConfigError(
                        f"Camera '{key}' has overlapping zone definitions '{zone.name}' and '{other.name}'."
                    )


def _polygons_overlap(first: tuple[Point, ...], second: tuple[Point, ...]) -> bool:
    for index, start in enumerate(first):
        end = first[(index + 1) % len(first)]
        for other_index, other_start in enumerate(second):
            other_end = second[(other_index + 1) % len(second)]
            if _segments_intersect(start, end, other_start, other_end):
                return True
    return point_in_polygon(first[0], second) or point_in_polygon(second[0], first)


def _validate_polygon(points: tuple[Point, ...], name: str) -> None:
    area = sum(
        point[0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * point[1]
        for index, point in enumerate(points)
    )
    if abs(area) <= 1e-10:
        raise TrackingConfigError(f"{name}.points must form a polygon with non-zero area.")
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        if start == end:
            raise TrackingConfigError(f"{name}.points contains a zero-length edge.")
        for other_index in range(index + 1, len(points)):
            if other_index in {index, (index + 1) % len(points)}:
                continue
            if index == 0 and other_index == len(points) - 1:
                continue
            other_start = points[other_index]
            other_end = points[(other_index + 1) % len(points)]
            if _segments_intersect(start, end, other_start, other_end):
                raise TrackingConfigError(f"{name}.points must not self-intersect.")


def _coordinate(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise TrackingConfigError(f"{name} coordinates must be finite non-negative numbers.")
    return float(value)


def _required_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TrackingConfigError(f"{name}.name must be a non-empty string.")
    return value.strip()


def _invalid_polygon_point(name: str) -> NoReturn:
    raise TrackingConfigError(f"{name}.points entries must be [x, y] pairs.")


def _reject_unknown(value: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise TrackingConfigError(f"{name} has unknown field(s): {', '.join(unknown)}.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise TrackingConfigError(f"Duplicate JSON key '{key}'.")
        result[key] = value
    return result
