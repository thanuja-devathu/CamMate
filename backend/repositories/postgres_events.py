"""PostgreSQL event repository with partition-safe global event IDs."""

import asyncio
from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from app.events import EventEnvelope, EventType
from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import EventQuery, RepositoryError


_EVENT_COLUMNS = """
    event_id, event_time, created_at, camera_id, session_id, event_type,
    confidence, snapshot_path, metadata_json
"""


class EventRepositoryError(RepositoryError):
    """Event persistence failed or an event ID was reused with different content."""


def _stored_metadata(event: EventEnvelope) -> dict[str, Any]:
    serialized = event.model_dump(mode="json")
    return {
        "_storage_v1": {
            "metadata": serialized["metadata"],
            "payload": {
                key: serialized[key]
                for key in (event.model_extra or {})
            },
        }
    }


def _event_from_row(row) -> EventEnvelope:
    event_id, event_time, created_at, camera_id, session_id, event_type, confidence, snapshot_path, metadata = row
    metadata = metadata or {}
    if not isinstance(metadata, dict):
        raise EventRepositoryError("Stored event metadata is not a JSON object.")
    storage = metadata.get("_storage_v1")
    if isinstance(storage, dict):
        event_metadata = storage.get("metadata", {})
        payload = storage.get("payload", {})
    else:
        event_metadata = metadata
        payload = {}
    if not isinstance(event_metadata, dict) or not isinstance(payload, dict):
        raise EventRepositoryError("Stored event metadata has an invalid shape.")
    return EventEnvelope(
        event_id=event_id,
        event_time=event_time,
        created_at=created_at,
        camera_id=camera_id,
        session_id=session_id,
        event_type=EventType(event_type),
        confidence=confidence,
        snapshot_path=snapshot_path,
        metadata=event_metadata,
        **payload,
    )


class PostgresEventRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database

    async def persist(self, event: EventEnvelope) -> None:
        if event.event_time < self._database.activation_time:
            raise EventRepositoryError("Event is before the configured activation time.")
        try:
            await asyncio.to_thread(self._persist, event)
        except psycopg.Error as error:
            raise EventRepositoryError(
                f"PostgreSQL event write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise EventRepositoryError("PostgreSQL event store is unavailable.") from error

    def _persist(self, event: EventEnvelope) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self.persist_on_connection(connection, event)

    def persist_on_connection(self, connection, event: EventEnvelope) -> None:
        if event.event_time < self._database.activation_time:
            raise EventRepositoryError("Event is before the configured activation time.")
        payload = event.model_extra or {}
        description = payload.get("description", payload.get("summary", payload.get("message")))
        if description is not None and not isinstance(description, str):
            raise EventRepositoryError("Event description must be text.")
        is_legacy = (
            event.camera_id is None
            and event.event_type not in {EventType.SUMMARY_GENERATED, EventType.SCENE_SUMMARIZED}
        )

        connection.execute(
            "SELECT ensure_month_partition('public.events'::regclass, %s)",
            (event.event_time,),
        )
        connection.execute(
            """
            INSERT INTO event_id_registry (event_id, event_time)
            VALUES (%s, %s)
            ON CONFLICT (event_id) DO NOTHING
            """,
            (event.event_id, event.event_time),
        )
        registered = connection.execute(
            "SELECT event_time FROM event_id_registry WHERE event_id = %s",
            (event.event_id,),
        ).fetchone()
        if registered is None or registered[0] != event.event_time:
            raise EventRepositoryError("Event ID is already registered with a different event_time.")

        inserted = connection.execute(
            """
            INSERT INTO events (
                event_id, event_time, created_at, camera_id, session_id, event_type,
                confidence, description, snapshot_path, metadata_json, is_legacy
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (event_id, event_time) DO NOTHING
            RETURNING event_id
            """,
            (
                event.event_id,
                event.event_time,
                event.created_at,
                event.camera_id,
                event.session_id,
                event.event_type.value,
                event.confidence,
                description,
                event.snapshot_path,
                Jsonb(_stored_metadata(event)),
                is_legacy,
            ),
        ).fetchone()
        if inserted is not None:
            return

        existing = connection.execute(
            """
            SELECT camera_id, session_id, event_type, confidence, description,
                   snapshot_path, metadata_json, is_legacy
            FROM events WHERE event_id = %s AND event_time = %s
            """,
            (event.event_id, event.event_time),
        ).fetchone()
        expected = (
            event.camera_id,
            event.session_id,
            event.event_type.value,
            event.confidence,
            description,
            event.snapshot_path,
            _stored_metadata(event),
            is_legacy,
        )
        if existing != expected:
            raise EventRepositoryError("Event ID was replayed with different event data.")

    async def get(self, event_id: UUID, event_time: datetime | None = None) -> EventEnvelope | None:
        try:
            return await asyncio.to_thread(self._get, event_id, event_time)
        except psycopg.Error as error:
            raise EventRepositoryError(
                f"PostgreSQL event query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise EventRepositoryError("PostgreSQL event store is unavailable.") from error

    def _get(self, event_id: UUID, event_time: datetime | None) -> EventEnvelope | None:
        with self._database.connection() as connection:
            with connection.transaction():
                if event_time is None:
                    registry = connection.execute(
                        "SELECT event_time FROM event_id_registry WHERE event_id = %s",
                        (event_id,),
                    ).fetchone()
                    if registry is None:
                        return None
                    event_time = registry[0]
                if event_time < self._database.activation_time:
                    return None
                row = connection.execute(
                    f"SELECT {_EVENT_COLUMNS} FROM events WHERE event_id = %s AND event_time = %s",
                    (event_id, event_time),
                ).fetchone()
                return _event_from_row(row) if row is not None else None

    async def query(self, query: EventQuery) -> list[EventEnvelope]:
        try:
            return await asyncio.to_thread(self._query, query)
        except psycopg.Error as error:
            raise EventRepositoryError(
                f"PostgreSQL event query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise EventRepositoryError("PostgreSQL event store is unavailable.") from error

    def _query(self, query: EventQuery) -> list[EventEnvelope]:
        conditions = ["event_time >= %s"]
        params = [self._database.activation_time]
        if query.camera_id is not None:
            conditions.append("camera_id = %s")
            params.append(query.camera_id)
        if query.session_id is not None:
            conditions.append("session_id = %s")
            params.append(query.session_id)
        if query.event_type is not None:
            conditions.append("event_type = %s")
            params.append(query.event_type.value)
        elif query.event_types:
            conditions.append("event_type = ANY(%s)")
            params.append([event_type.value for event_type in query.event_types])
        if query.start_time is not None:
            conditions.append("event_time >= %s")
            params.append(max(query.start_time, self._database.activation_time))
        if query.end_time is not None:
            conditions.append("event_time <= %s")
            params.append(query.end_time)
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        params.extend((query.limit, query.offset))
        statement = (
            f"SELECT {_EVENT_COLUMNS} FROM events{where} "
            "ORDER BY event_time DESC, event_id ASC LIMIT %s OFFSET %s"
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
                return [_event_from_row(row) for row in rows]

    async def count_by_type(
        self,
        event_types: Sequence[EventType],
        start_time: datetime,
        end_time: datetime,
        camera_id: UUID | None = None,
    ) -> dict[EventType, int]:
        if not event_types:
            raise ValueError("At least one event type is required")
        if start_time.tzinfo is None or start_time.utcoffset() is None:
            raise ValueError("start_time must include a timezone")
        if end_time.tzinfo is None or end_time.utcoffset() is None:
            raise ValueError("end_time must include a timezone")
        if start_time > end_time:
            raise ValueError("start_time must not be after end_time")
        try:
            return await asyncio.to_thread(
                self._count_by_type,
                tuple(dict.fromkeys(event_types)),
                start_time,
                end_time,
                camera_id,
            )
        except psycopg.Error as error:
            raise EventRepositoryError(
                f"PostgreSQL event aggregation failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise EventRepositoryError("PostgreSQL event store is unavailable.") from error

    def _count_by_type(
        self,
        event_types: tuple[EventType, ...],
        start_time: datetime,
        end_time: datetime,
        camera_id: UUID | None,
    ) -> dict[EventType, int]:
        conditions = ["event_time >= %s", "event_time <= %s", "event_type = ANY(%s)"]
        params: list[object] = [
            max(start_time, self._database.activation_time),
            end_time,
            [event_type.value for event_type in event_types],
        ]
        if camera_id is not None:
            conditions.append("camera_id = %s")
            params.append(camera_id)
        statement = (
            "SELECT event_type, COUNT(*) FROM events WHERE "
            + " AND ".join(conditions)
            + " GROUP BY event_type"
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return {EventType(event_type): count for event_type, count in rows}
