"""PostgreSQL persistence for tracks, occupancy history, and camera zones."""

import asyncio
from datetime import datetime, timezone
from typing import Sequence
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from app.events import EventType
from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import OccupancyQuery, OccupancyTrendQuery, RepositoryError, TrackQuery
from services.tracking.models import (
    CrossingDirection,
    CrossingKind,
    CrossingLine,
    OccupancySnapshot,
    OccupancyTrendPoint,
    TrackIdentity,
    TrackRecord,
    ZoneDefinition,
)


# crossing_lines.event_kind stores the event type a crossing publishes.
_KIND_TO_EVENT = {CrossingKind.ENTERED: EventType.PERSON_ENTERED, CrossingKind.EXITED: EventType.PERSON_EXITED}
_EVENT_TO_KIND = {event: kind for kind, event in _KIND_TO_EVENT.items()}


class TrackingRepositoryError(RepositoryError):
    """Track, occupancy, or zone persistence failed."""


class PostgresTrackRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database

    async def upsert_tracks(self, tracks: Sequence[TrackRecord]) -> None:
        tracks = tuple(tracks)
        if not tracks:
            return
        if any(track.started_at < self._database.activation_time for track in tracks):
            raise TrackingRepositoryError("Track is before the configured activation time.")
        try:
            await asyncio.to_thread(self._upsert_tracks, tracks)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL track write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL track store is unavailable.") from error

    def _upsert_tracks(self, tracks: Sequence[TrackRecord]) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self.upsert_on_connection(connection, tracks)

    def upsert_on_connection(self, connection, tracks: Sequence[TrackRecord]) -> None:
        for track in tracks:
            identity = track.identity
            connection.execute(
                """
                INSERT INTO tracks (
                    camera_id, session_id, track_id, started_at, ended_at, last_seen
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (camera_id, session_id, track_id) DO UPDATE SET
                    started_at = LEAST(tracks.started_at, EXCLUDED.started_at),
                    ended_at = COALESCE(tracks.ended_at, EXCLUDED.ended_at),
                    last_seen = GREATEST(tracks.last_seen, EXCLUDED.last_seen)
                WHERE tracks.ended_at IS NULL OR EXCLUDED.last_seen <= tracks.ended_at
                """,
                (
                    identity.camera_id,
                    identity.session_id,
                    identity.track_id,
                    track.started_at,
                    track.ended_at,
                    track.last_seen,
                ),
            )

    async def end_tracks(
        self,
        camera_id: UUID,
        session_id: UUID,
        track_ids: Sequence[int],
        ended_at: datetime,
    ) -> None:
        if not track_ids:
            return
        ended_at = _utc_datetime(ended_at, "ended_at")
        if ended_at < self._database.activation_time:
            raise TrackingRepositoryError("Track end time is before the configured activation time.")
        if any(track_id < 1 for track_id in track_ids):
            raise ValueError("track_ids must be positive integers")
        try:
            await asyncio.to_thread(
                self._end_tracks,
                camera_id,
                session_id,
                tuple(dict.fromkeys(track_ids)),
                ended_at,
            )
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL track update failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL track store is unavailable.") from error

    def _end_tracks(
        self,
        camera_id: UUID,
        session_id: UUID,
        track_ids: Sequence[int],
        ended_at: datetime,
    ) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self.end_on_connection(connection, camera_id, session_id, track_ids, ended_at)

    @staticmethod
    def end_on_connection(connection, camera_id, session_id, track_ids, ended_at) -> None:
        for track_id in track_ids:
            connection.execute(
                """
                UPDATE tracks
                   SET ended_at = %s
                 WHERE camera_id = %s AND session_id = %s AND track_id = %s
                   AND ended_at IS NULL
                """,
                (ended_at, camera_id, session_id, track_id),
            )

    async def query_tracks(self, query: TrackQuery) -> list[TrackRecord]:
        try:
            return await asyncio.to_thread(self._query_tracks, query)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL track query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL track store is unavailable.") from error

    async def get_track(self, identity: TrackIdentity) -> TrackRecord | None:
        try:
            return await asyncio.to_thread(self._get_track, identity)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL track query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL track store is unavailable.") from error

    def _get_track(self, identity: TrackIdentity) -> TrackRecord | None:
        with self._database.connection() as connection:
            with connection.transaction():
                row = connection.execute(
                    """
                    SELECT camera_id, session_id, track_id, started_at, last_seen, ended_at
                      FROM tracks
                     WHERE camera_id = %s AND session_id = %s AND track_id = %s
                       AND started_at >= %s
                    """,
                    (
                        identity.camera_id,
                        identity.session_id,
                        identity.track_id,
                        self._database.activation_time,
                    ),
                ).fetchone()
        return TrackRecord(TrackIdentity(row[0], row[1], row[2]), row[3], row[4], row[5]) if row else None

    def _query_tracks(self, query: TrackQuery) -> list[TrackRecord]:
        conditions = ["camera_id = %s", "started_at >= %s"]
        params: list[object] = [query.camera_id, self._database.activation_time]
        if query.session_id is not None:
            conditions.append("session_id = %s")
            params.append(query.session_id)
        if query.start_time is not None:
            conditions.append("last_seen >= %s")
            params.append(max(query.start_time, self._database.activation_time))
        if query.end_time is not None:
            conditions.append("started_at <= %s")
            params.append(query.end_time)
        params.extend((query.limit, query.offset))
        statement = (
            "SELECT camera_id, session_id, track_id, started_at, last_seen, ended_at "
            f"FROM tracks WHERE {' AND '.join(conditions)} "
            "ORDER BY started_at DESC, track_id ASC LIMIT %s OFFSET %s"
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [
            TrackRecord(TrackIdentity(row[0], row[1], row[2]), row[3], row[4], row[5])
            for row in rows
        ]


class PostgresOccupancyRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database

    async def persist_snapshots(self, snapshots: Sequence[OccupancySnapshot]) -> None:
        snapshots = tuple(snapshots)
        if not snapshots:
            return
        if any(snapshot.event_time < self._database.activation_time for snapshot in snapshots):
            raise TrackingRepositoryError("Occupancy record is before the configured activation time.")
        try:
            await asyncio.to_thread(self._persist_snapshots, snapshots)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL occupancy write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL occupancy store is unavailable.") from error

    def _persist_snapshots(self, snapshots: Sequence[OccupancySnapshot]) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self.persist_on_connection(connection, snapshots)

    def persist_on_connection(self, connection, snapshots: Sequence[OccupancySnapshot]) -> None:
        for snapshot in snapshots:
            connection.execute(
                "SELECT ensure_month_partition('public.occupancy'::regclass, %s)",
                (snapshot.event_time,),
            )
            inserted = connection.execute(
                """
                INSERT INTO occupancy (
                    occupancy_id, event_time, created_at, camera_id, session_id, zone_id,
                    occupancy_count, entries_count, exits_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (occupancy_id, event_time) DO NOTHING
                RETURNING occupancy_id
                """,
                (
                    snapshot.occupancy_id,
                    snapshot.event_time,
                    snapshot.created_at,
                    snapshot.camera_id,
                    snapshot.session_id,
                    snapshot.zone_id,
                    snapshot.occupancy_count,
                    snapshot.entries_count,
                    snapshot.exits_count,
                ),
            ).fetchone()
            if inserted is not None:
                continue
            existing = connection.execute(
                """
                SELECT created_at, camera_id, session_id, zone_id,
                       occupancy_count, entries_count, exits_count
                  FROM occupancy
                 WHERE occupancy_id = %s AND event_time = %s
                """,
                (snapshot.occupancy_id, snapshot.event_time),
            ).fetchone()
            expected = (
                snapshot.created_at,
                snapshot.camera_id,
                snapshot.session_id,
                snapshot.zone_id,
                snapshot.occupancy_count,
                snapshot.entries_count,
                snapshot.exits_count,
            )
            if existing != expected:
                raise TrackingRepositoryError("Occupancy ID was replayed with different snapshot data.")

    async def query_snapshots(self, query: OccupancyQuery) -> list[OccupancySnapshot]:
        try:
            return await asyncio.to_thread(self._query_snapshots, query)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL occupancy query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL occupancy store is unavailable.") from error

    def _query_snapshots(self, query: OccupancyQuery) -> list[OccupancySnapshot]:
        conditions = ["event_time >= %s"]
        params: list[object] = [self._database.activation_time]
        if query.camera_id is not None:
            conditions.append("camera_id = %s")
            params.append(query.camera_id)
        if query.zone_id is not None:
            conditions.append("zone_id = %s")
            params.append(query.zone_id)
        if query.start_time is not None:
            conditions.append("event_time >= %s")
            params.append(max(query.start_time, self._database.activation_time))
        if query.end_time is not None:
            conditions.append("event_time <= %s")
            params.append(query.end_time)
        params.extend((query.limit, query.offset))
        statement = (
            "SELECT occupancy_id, camera_id, session_id, zone_id, event_time, created_at, "
            "occupancy_count, entries_count, exits_count "
            f"FROM occupancy WHERE {' AND '.join(conditions)} "
            "ORDER BY event_time DESC, created_at DESC, occupancy_id ASC LIMIT %s OFFSET %s"
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [
            OccupancySnapshot(
                occupancy_id=row[0],
                camera_id=row[1],
                session_id=row[2],
                zone_id=row[3],
                event_time=row[4],
                created_at=row[5],
                occupancy_count=row[6],
                entries_count=row[7],
                exits_count=row[8],
            )
            for row in rows
        ]

    async def current_snapshots(self, camera_id: UUID | None = None) -> list[OccupancySnapshot]:
        try:
            return await asyncio.to_thread(self._current_snapshots, camera_id)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL current occupancy query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL occupancy store is unavailable.") from error

    async def query_trends(self, query: OccupancyTrendQuery) -> list[OccupancyTrendPoint]:
        try:
            return await asyncio.to_thread(self._query_trends, query)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL occupancy trend query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL occupancy store is unavailable.") from error

    def _query_trends(self, query: OccupancyTrendQuery) -> list[OccupancyTrendPoint]:
        effective_start = max(query.start_time, self._database.activation_time)
        conditions = ["event_time >= %s", "event_time <= %s"]
        params: list[object] = [
            f"{query.bucket_minutes} minutes",
            datetime(2000, 1, 1, tzinfo=timezone.utc),
            effective_start,
            query.end_time,
        ]
        if query.camera_id is not None:
            conditions.append("camera_id = %s")
            params.append(query.camera_id)
        if query.zone_id is not None:
            conditions.append("zone_id = %s")
            params.append(query.zone_id)
        params.extend((query.limit, query.offset))
        statement = (
            """
            WITH bucketed AS (
                SELECT occupancy_id, camera_id, session_id, zone_id, event_time, created_at,
                       occupancy_count, entries_count, exits_count,
                       date_bin(%s::interval, event_time, %s::timestamptz) AS bucket_start
                  FROM occupancy
                 WHERE """
            + " AND ".join(conditions)
            + """
            ), latest AS (
                SELECT DISTINCT ON (camera_id, session_id, zone_id, bucket_start)
                       camera_id, session_id, zone_id, bucket_start, event_time,
                       occupancy_count, entries_count, exits_count
                  FROM bucketed
                 ORDER BY camera_id, session_id, zone_id, bucket_start,
                          event_time DESC, created_at DESC, occupancy_id DESC
            )
            SELECT camera_id, session_id, zone_id, bucket_start, event_time,
                   occupancy_count, entries_count, exits_count
              FROM latest
             ORDER BY bucket_start DESC, camera_id, session_id, zone_id
             LIMIT %s OFFSET %s
            """
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [
            OccupancyTrendPoint(
                camera_id=row[0],
                session_id=row[1],
                zone_id=row[2],
                bucket_start=row[3],
                sampled_at=row[4],
                occupancy_count=row[5],
                entries_count=row[6],
                exits_count=row[7],
            )
            for row in rows
        ]

    def _current_snapshots(self, camera_id: UUID | None) -> list[OccupancySnapshot]:
        conditions = ["o.event_time >= %s", "s.ended_at IS NULL"]
        params: list[object] = [self._database.activation_time]
        if camera_id is not None:
            conditions.append("o.camera_id = %s")
            params.append(camera_id)
        statement = (
            """
            SELECT DISTINCT ON (o.camera_id, o.session_id, o.zone_id)
                   o.occupancy_id, o.camera_id, o.session_id, o.zone_id, o.event_time,
                   o.created_at, o.occupancy_count, o.entries_count, o.exits_count
              FROM occupancy AS o
              JOIN camera_sessions AS s
                ON s.camera_id = o.camera_id AND s.session_id = o.session_id
             WHERE """
            + " AND ".join(conditions)
            + """
             ORDER BY o.camera_id, o.session_id, o.zone_id,
                      o.event_time DESC, o.created_at DESC, o.occupancy_id DESC
            """
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [
            OccupancySnapshot(
                occupancy_id=row[0],
                camera_id=row[1],
                session_id=row[2],
                zone_id=row[3],
                event_time=row[4],
                created_at=row[5],
                occupancy_count=row[6],
                entries_count=row[7],
                exits_count=row[8],
            )
            for row in rows
        ]


class PostgresZoneRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database

    async def save_zone(self, camera_id: UUID, zone: ZoneDefinition) -> None:
        try:
            await asyncio.to_thread(self._save_zone, camera_id, zone)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL zone write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL zone store is unavailable.") from error

    def _save_zone(self, camera_id: UUID, zone: ZoneDefinition) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self._write_zone(connection, camera_id, zone)

    @staticmethod
    def _write_zone(connection, camera_id: UUID, zone: ZoneDefinition) -> None:
        connection.execute(
            """
            INSERT INTO zones (
                camera_id, zone_id, name, polygon_json, initial_occupancy,
                loitering_seconds, crowd_threshold, restricted
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (camera_id, zone_id) DO UPDATE SET
                name = EXCLUDED.name,
                polygon_json = EXCLUDED.polygon_json,
                initial_occupancy = EXCLUDED.initial_occupancy,
                loitering_seconds = EXCLUDED.loitering_seconds,
                crowd_threshold = EXCLUDED.crowd_threshold,
                restricted = EXCLUDED.restricted,
                updated_at = now()
            """,
            (
                camera_id,
                zone.zone_id,
                zone.name,
                Jsonb([list(point) for point in zone.polygon]),
                zone.initial_occupancy,
                zone.loitering_seconds,
                zone.crowd_threshold,
                zone.restricted,
            ),
        )

    async def save_line(self, camera_id: UUID, line: CrossingLine) -> None:
        try:
            await asyncio.to_thread(self._save_line, camera_id, line)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL crossing-line write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL zone store is unavailable.") from error

    def _save_line(self, camera_id: UUID, line: CrossingLine) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self._write_line(connection, camera_id, line)

    @staticmethod
    def _write_line(connection, camera_id: UUID, line: CrossingLine) -> None:
        connection.execute(
            """
            INSERT INTO crossing_lines (
                camera_id, line_id, name, zone_id, start_point, end_point, enter_direction, event_kind
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (camera_id, line_id) DO UPDATE SET
                name = EXCLUDED.name,
                zone_id = EXCLUDED.zone_id,
                start_point = EXCLUDED.start_point,
                end_point = EXCLUDED.end_point,
                enter_direction = EXCLUDED.enter_direction,
                event_kind = EXCLUDED.event_kind,
                updated_at = now()
            """,
            (
                camera_id,
                line.line_id,
                line.name or str(line.line_id),
                line.zone_id,
                Jsonb(list(line.start)),
                Jsonb(list(line.end)),
                line.enter_direction.value,
                _KIND_TO_EVENT[line.event_kind].value if line.event_kind is not None else None,
            ),
        )

    async def register_camera(
        self,
        camera_id: UUID,
        name: str,
        zones: Sequence[ZoneDefinition],
        lines: Sequence[CrossingLine],
    ) -> None:
        """Create the configured camera and bring its zones and crossing lines up to date, in one transaction.

        Sessions, occupancy and events reference these rows, so a fresh database needs them before tracking starts.
        """
        try:
            await asyncio.to_thread(self._register_camera, camera_id, name, tuple(zones), tuple(lines))
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL camera registration failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL zone store is unavailable.") from error

    def _register_camera(
        self,
        camera_id: UUID,
        name: str,
        zones: tuple[ZoneDefinition, ...],
        lines: tuple[CrossingLine, ...],
    ) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                connection.execute(
                    "INSERT INTO cameras (camera_id, name, source) VALUES (%s, %s, 'configured') "
                    "ON CONFLICT (camera_id) DO NOTHING",
                    (camera_id, name),
                )
                for zone in zones:
                    self._write_zone(connection, camera_id, zone)
                for line in lines:
                    self._write_line(connection, camera_id, line)

    async def list_configuration(
        self,
        camera_id: UUID,
    ) -> tuple[tuple[ZoneDefinition, ...], tuple[CrossingLine, ...]]:
        try:
            return await asyncio.to_thread(self._list_configuration, camera_id)
        except psycopg.Error as error:
            raise TrackingRepositoryError(
                f"PostgreSQL zone query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingRepositoryError("PostgreSQL zone store is unavailable.") from error

    def _list_configuration(
        self,
        camera_id: UUID,
    ) -> tuple[tuple[ZoneDefinition, ...], tuple[CrossingLine, ...]]:
        with self._database.connection() as connection:
            with connection.transaction():
                zone_rows = connection.execute(
                    """
                    SELECT zone_id, name, polygon_json, initial_occupancy, loitering_seconds,
                           crowd_threshold, restricted
                      FROM zones WHERE camera_id = %s ORDER BY name, zone_id
                    """,
                    (camera_id,),
                ).fetchall()
                line_rows = connection.execute(
                    """
                    SELECT line_id, name, zone_id, start_point, end_point, enter_direction, event_kind
                      FROM crossing_lines WHERE camera_id = %s ORDER BY line_id
                    """,
                    (camera_id,),
                ).fetchall()
        zones = tuple(
            ZoneDefinition(
                zone_id=row[0],
                name=row[1],
                polygon=tuple(tuple(point) for point in row[2]),
                initial_occupancy=row[3],
                loitering_seconds=row[4],
                crowd_threshold=row[5],
                restricted=row[6],
            )
            for row in zone_rows
        )
        lines = tuple(
            CrossingLine(
                line_id=row[0],
                name="" if row[1] == str(row[0]) else row[1],
                zone_id=row[2],
                start=tuple(row[3]),
                end=tuple(row[4]),
                enter_direction=CrossingDirection(row[5]),
                event_kind=_EVENT_TO_KIND[EventType(row[6])] if row[6] is not None else None,
            )
            for row in line_rows
        )
        return zones, lines


def _utc_datetime(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone")
    return value.astimezone(timezone.utc)
