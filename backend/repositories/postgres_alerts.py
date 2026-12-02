"""PostgreSQL alert history repository, bounded by the activation timestamp."""

import asyncio
from datetime import datetime, timezone
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from app.events import EventEnvelope, EventType
from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import AlertQuery, RepositoryError
from repositories.postgres_events import PostgresEventRepository
from services.history.models import AlertRecord


class AlertRepositoryError(RepositoryError):
    """Alert history persistence or retrieval failed."""


class PostgresAlertRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database

    async def persist_alert(self, alert: AlertRecord) -> None:
        if (
            alert.event_time < self._database.activation_time
            or alert.event_event_time < self._database.activation_time
        ):
            raise AlertRepositoryError("Alert is before the configured activation time.")
        try:
            await asyncio.to_thread(self._persist_alert, alert)
        except psycopg.Error as error:
            raise AlertRepositoryError(
                f"PostgreSQL alert write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AlertRepositoryError("PostgreSQL alert store is unavailable.") from error

    def _persist_alert(self, alert: AlertRecord) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self.persist_on_connection(connection, alert)

    def persist_on_connection(self, connection, alert: AlertRecord) -> None:
        if (
            alert.event_time < self._database.activation_time
            or alert.event_event_time < self._database.activation_time
        ):
            raise AlertRepositoryError("Alert is before the configured activation time.")
        connection.execute(
            "SELECT ensure_month_partition('public.alerts'::regclass, %s)",
            (alert.event_time,),
        )
        connection.execute(
            """
            INSERT INTO alert_id_registry (alert_id, event_time)
            VALUES (%s, %s)
            ON CONFLICT (alert_id) DO NOTHING
            """,
            (alert.alert_id, alert.event_time),
        )
        registered = connection.execute(
            "SELECT event_time FROM alert_id_registry WHERE alert_id = %s",
            (alert.alert_id,),
        ).fetchone()
        if registered is None or registered[0] != alert.event_time:
            raise AlertRepositoryError("Alert ID is already registered with a different event_time.")

        inserted = connection.execute(
            """
            INSERT INTO alerts (
                alert_id, event_time, created_at, resolved_at, rule_id,
                event_id, event_event_time, status, severity, metadata_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (alert_id, event_time) DO NOTHING
            RETURNING alert_id
            """,
            (
                alert.alert_id,
                alert.event_time,
                alert.created_at,
                alert.resolved_at,
                alert.rule_id,
                alert.event_id,
                alert.event_event_time,
                alert.status,
                alert.severity,
                Jsonb(alert.metadata),
            ),
        ).fetchone()
        if inserted is not None:
            return

        existing = connection.execute(
            """
            SELECT created_at, resolved_at, rule_id, event_id, event_event_time,
                   status, severity, metadata_json
              FROM alerts
             WHERE alert_id = %s AND event_time = %s
            """,
            (alert.alert_id, alert.event_time),
        ).fetchone()
        expected = (
            alert.created_at,
            alert.resolved_at,
            alert.rule_id,
            alert.event_id,
            alert.event_event_time,
            alert.status,
            alert.severity,
            alert.metadata,
        )
        immutable_existing = existing[:1] + existing[2:5] + existing[6:] if existing else None
        immutable_expected = expected[:1] + expected[2:5] + expected[6:]
        advanced = (
            existing is not None and alert.status == "open"
            and existing[5] in {"acknowledged", "resolved"}
        )
        if existing != expected and not (advanced and immutable_existing == immutable_expected):
            raise AlertRepositoryError("Alert ID was replayed with different alert data.")

    async def persist_weapon_event(
        self, event: EventEnvelope, alert: AlertRecord | None
    ) -> None:
        if event.event_type not in {EventType.WEAPON_DETECTED, EventType.THREAT_DETECTED}:
            raise AlertRepositoryError("Expected a weapon or threat event.")
        if alert is not None and (
            alert.event_id != event.event_id or alert.event_event_time != event.event_time
        ):
            raise AlertRepositoryError("Weapon alert must reference its event.")
        try:
            await asyncio.to_thread(self._persist_weapon_event, event, alert)
        except psycopg.Error as error:
            raise AlertRepositoryError(
                f"PostgreSQL weapon write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AlertRepositoryError("PostgreSQL weapon store is unavailable.") from error

    def _persist_weapon_event(self, event: EventEnvelope, alert: AlertRecord | None) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                PostgresEventRepository(self._database).persist_on_connection(connection, event)
                if alert is not None:
                    self.persist_on_connection(connection, alert)

    async def resolve_alert(self, alert_id: UUID, resolved_at: datetime) -> bool:
        resolved_at = _utc_datetime(resolved_at, "resolved_at")
        if resolved_at < self._database.activation_time:
            raise AlertRepositoryError("Alert resolution is before the configured activation time.")
        try:
            return await asyncio.to_thread(self._resolve_alert, alert_id, resolved_at)
        except psycopg.Error as error:
            raise AlertRepositoryError(
                f"PostgreSQL alert update failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AlertRepositoryError("PostgreSQL alert store is unavailable.") from error

    async def acknowledge_alert(self, alert_id: UUID) -> bool:
        try:
            return await asyncio.to_thread(self._acknowledge_alert, alert_id)
        except psycopg.Error as error:
            raise AlertRepositoryError(
                f"PostgreSQL alert update failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AlertRepositoryError("PostgreSQL alert store is unavailable.") from error

    def _acknowledge_alert(self, alert_id: UUID) -> bool:
        with self._database.connection() as connection:
            with connection.transaction():
                registered = connection.execute(
                    "SELECT event_time FROM alert_id_registry WHERE alert_id = %s", (alert_id,),
                ).fetchone()
                if registered is None or registered[0] < self._database.activation_time:
                    return False
                updated = connection.execute(
                    """
                    UPDATE alerts SET status = 'acknowledged'
                     WHERE alert_id = %s AND event_time = %s AND status = 'open'
                    RETURNING alert_id
                    """,
                    (alert_id, registered[0]),
                ).fetchone()
                return updated is not None

    def _resolve_alert(self, alert_id: UUID, resolved_at: datetime) -> bool:
        with self._database.connection() as connection:
            with connection.transaction():
                registered = connection.execute(
                    "SELECT event_time FROM alert_id_registry WHERE alert_id = %s",
                    (alert_id,),
                ).fetchone()
                if registered is None or registered[0] < self._database.activation_time:
                    return False
                updated = connection.execute(
                    """
                    UPDATE alerts
                       SET status = 'resolved', resolved_at = %s
                     WHERE alert_id = %s AND event_time = %s AND status <> 'resolved'
                    RETURNING alert_id
                    """,
                    (resolved_at, alert_id, registered[0]),
                ).fetchone()
                return updated is not None

    async def query_alerts(self, query: AlertQuery) -> list[AlertRecord]:
        try:
            return await asyncio.to_thread(self._query_alerts, query)
        except psycopg.Error as error:
            raise AlertRepositoryError(
                f"PostgreSQL alert query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AlertRepositoryError("PostgreSQL alert store is unavailable.") from error

    def _query_alerts(self, query: AlertQuery) -> list[AlertRecord]:
        conditions = ["a.event_time >= %s", "a.event_event_time >= %s", "e.event_time >= %s"]
        params: list[object] = [
            self._database.activation_time,
            self._database.activation_time,
            self._database.activation_time,
        ]
        if query.camera_id is not None:
            conditions.append("e.camera_id = %s")
            params.append(query.camera_id)
        if query.status is not None:
            conditions.append("a.status = %s")
            params.append(query.status)
        if query.start_time is not None:
            start_time = max(query.start_time, self._database.activation_time)
            conditions.append("a.event_time >= %s")
            params.append(start_time)
        if query.end_time is not None:
            conditions.append("a.event_time <= %s")
            params.append(query.end_time)
        params.extend((query.limit, query.offset))
        statement = (
            """
            SELECT a.alert_id, a.event_time, a.created_at, a.resolved_at, a.rule_id,
                   a.event_id, a.event_event_time, a.status, a.severity, a.metadata_json,
                   e.camera_id, e.session_id, e.event_type, e.description, e.snapshot_path, e.metadata_json
              FROM alerts AS a
              JOIN events AS e
                ON e.event_id = a.event_id AND e.event_time = a.event_event_time
             WHERE """
            + " AND ".join(conditions)
            + " ORDER BY a.event_time DESC, a.alert_id ASC LIMIT %s OFFSET %s"
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [
            AlertRecord(
                alert_id=row[0],
                event_time=row[1],
                created_at=row[2],
                resolved_at=row[3],
                rule_id=row[4],
                event_id=row[5],
                event_event_time=row[6],
                status=row[7],
                severity=row[8],
                metadata=row[9] or {},
                camera_id=row[10],
                session_id=row[11],
                event_type=row[12],
                event_description=row[13],
                event_snapshot_path=row[14],
                event_verification=(row[15] or {}).get("_storage_v1", {}).get("metadata", {}).get("verification"),
            )
            for row in rows
        ]


def _utc_datetime(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone")
    return value.astimezone(timezone.utc)
