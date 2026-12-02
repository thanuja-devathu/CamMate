"""PostgreSQL persistence and activation-bounded retrieval for generated summaries."""

import asyncio
from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb

from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import RepositoryError, SummaryQuery, SummaryRepository
from repositories.postgres_events import PostgresEventRepository
from repositories.postgres_analysis_status import PostgresAnalysisStatusRepository
from services.history.models import SummaryRecord


class SummaryRepositoryError(RepositoryError):
    """Summary history persistence or retrieval failed."""


class PostgresSummaryRepository(SummaryRepository):
    def __init__(self, database: PostgresDatabase):
        self._database = database
        self._events = PostgresEventRepository(database)
        self._analysis = PostgresAnalysisStatusRepository(database)

    async def persist_summary(self, summary: SummaryRecord, events=(), analysis_statuses=()) -> bool:
        if (
            summary.start_time < self._database.activation_time
            or summary.generated_at < self._database.activation_time
        ):
            raise SummaryRepositoryError("Summary is before the configured activation time.")
        if any(
            reference.get("event_time") is not None
            and _parse_event_time(reference["event_time"]) < self._database.activation_time
            for reference in summary.source_references
        ):
            raise SummaryRepositoryError("Summary references data before the configured activation time.")
        if any(event.event_time < self._database.activation_time for event in events):
            raise SummaryRepositoryError("Summary event is before the configured activation time.")
        try:
            return await asyncio.to_thread(self._persist_summary, summary, tuple(events), tuple(analysis_statuses))
        except psycopg.Error as error:
            raise SummaryRepositoryError(
                f"PostgreSQL summary write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise SummaryRepositoryError("PostgreSQL summary store is unavailable.") from error

    def _persist_summary(self, summary: SummaryRecord, events, analysis_statuses=()) -> bool:
        with self._database.connection() as connection:
            with connection.transaction():
                inserted = connection.execute(
                    """
                    INSERT INTO summaries (
                        summary_id, camera_id, period_type, start_time, end_time,
                        summary_text, generated_at, facts_json, source_references_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    RETURNING summary_id
                    """,
                    (
                        summary.summary_id,
                        summary.camera_id,
                        summary.period_type,
                        summary.start_time,
                        summary.end_time,
                        summary.summary_text,
                        summary.generated_at,
                        Jsonb(summary.facts),
                        Jsonb(list(summary.source_references)),
                    ),
                ).fetchone()
                if inserted is not None:
                    for event in events:
                        self._events.persist_on_connection(connection, event)
                    for status in analysis_statuses:
                        self._analysis.persist_on_connection(connection, status)
                    return True

                existing_id = connection.execute(
                    """
                    SELECT camera_id, period_type, start_time, end_time, summary_text,
                           facts_json, source_references_json
                      FROM summaries WHERE summary_id = %s
                    """,
                    (summary.summary_id,),
                ).fetchone()
                expected = (
                    summary.camera_id,
                    summary.period_type,
                    summary.start_time,
                    summary.end_time,
                    summary.summary_text,
                    summary.facts,
                    list(summary.source_references),
                )
                if existing_id is not None:
                    if existing_id != expected:
                        raise SummaryRepositoryError("Summary ID was replayed with different summary data.")
                    return False
                existing_period = connection.execute(
                    """
                    SELECT summary_text, facts_json, source_references_json FROM summaries
                     WHERE camera_id IS NOT DISTINCT FROM %s
                       AND period_type = %s AND start_time = %s AND end_time = %s
                    """,
                    (summary.camera_id, summary.period_type, summary.start_time, summary.end_time),
                ).fetchone()
                if existing_period is None:
                    raise SummaryRepositoryError("Summary conflict could not be resolved.")
                if existing_period != (
                    summary.summary_text,
                    summary.facts,
                    list(summary.source_references),
                ):
                    raise SummaryRepositoryError("A different summary already exists for this period.")
                return False

    async def query_summaries(self, query: SummaryQuery) -> list[SummaryRecord]:
        try:
            return await asyncio.to_thread(self._query_summaries, query)
        except psycopg.Error as error:
            raise SummaryRepositoryError(
                f"PostgreSQL summary query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise SummaryRepositoryError("PostgreSQL summary store is unavailable.") from error

    def _query_summaries(self, query: SummaryQuery) -> list[SummaryRecord]:
        effective_start = max(query.start_time, self._database.activation_time)
        conditions = [
            "start_time >= %s",
            "generated_at >= %s",
            "end_time >= %s",
            "start_time <= %s",
            "period_type = %s",
        ]
        params: list[object] = [
            self._database.activation_time,
            self._database.activation_time,
            effective_start,
            query.end_time,
            query.period_type,
        ]
        if query.camera_id is not None:
            conditions.append("camera_id = %s")
            params.append(query.camera_id)
        params.extend((query.limit, query.offset))
        statement = (
            "SELECT summary_id, camera_id, period_type, start_time, end_time, summary_text, generated_at, "
            "facts_json, source_references_json "
            f"FROM summaries WHERE {' AND '.join(conditions)} "
            "ORDER BY start_time DESC, generated_at DESC, summary_id ASC LIMIT %s OFFSET %s"
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [
            SummaryRecord(
                summary_id=row[0],
                camera_id=row[1],
                period_type=row[2],
                start_time=row[3],
                end_time=row[4],
                summary_text=row[5],
                generated_at=row[6],
                facts=row[7] or {},
                source_references=tuple(row[8] or ()),
            )
            for row in rows
        ]


def _parse_event_time(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
