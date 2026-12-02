"""PostgreSQL storage for analysis execution evidence."""

import asyncio
from datetime import datetime, timezone
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import RepositoryError
from services.history.analysis_status import AnalysisStatus
from services.tracking.models import utc_timestamp


class AnalysisStatusRepositoryError(RepositoryError):
    """Analysis execution evidence could not be stored or retrieved."""


class PostgresAnalysisStatusRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database

    def owner_metadata(self) -> dict:
        from repositories.postgres_cameras import current_process_identity

        identity = current_process_identity()
        return {
            "deployment_id": str(self._database.deployment_id),
            "boot_id": str(identity.boot_id),
            "pid_namespace": identity.pid_namespace,
            "pid": identity.pid,
            "process_start": identity.process_start,
        }

    async def recover_interrupted_summaries(self) -> int:
        try:
            return await asyncio.to_thread(self._recover_interrupted_summaries)
        except psycopg.Error as error:
            raise AnalysisStatusRepositoryError(
                f"PostgreSQL analysis recovery failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AnalysisStatusRepositoryError("PostgreSQL analysis recovery is unavailable.") from error

    def _recover_interrupted_summaries(self) -> int:
        from repositories.postgres_cameras import ProcessIdentity, current_process_identity, owner_is_dead

        identity = current_process_identity()
        recovered = 0
        with self._database.connection() as connection:
            with connection.transaction():
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"cammate-summary-recovery:{self._database.deployment_id}",),
                )
                rows = connection.execute(
                    """
                    SELECT started.camera_id, started.session_id, started.started_at,
                           started.model_name, started.model_version, started.metadata_json
                      FROM analysis_status AS started
                     WHERE started.component = 'summary_generation'
                       AND started.metadata_json ->> 'state' = 'started'
                       AND started.metadata_json -> 'owner' ->> 'deployment_id' = %s
                       AND NOT EXISTS (
                           SELECT 1 FROM analysis_status AS terminal
                            WHERE terminal.camera_id = started.camera_id
                              AND terminal.session_id = started.session_id
                              AND terminal.component = started.component
                              AND terminal.metadata_json ->> 'terminal' = 'true'
                              AND terminal.metadata_json ->> 'run_id' = started.metadata_json ->> 'run_id'
                       )
                    """,
                    (str(self._database.deployment_id),),
                ).fetchall()
                for camera, session, started, model, version, metadata in rows:
                    owner = metadata.get("owner")
                    run_id = metadata.get("run_id")
                    try:
                        if not isinstance(owner, dict) or not isinstance(run_id, str):
                            raise ValueError("Invalid owner metadata")
                        UUID(run_id)
                        process = ProcessIdentity(
                            UUID(owner["boot_id"]), int(owner["pid_namespace"]),
                            int(owner["pid"]), int(owner["process_start"]),
                        )
                    except (KeyError, TypeError, ValueError):
                        raise AnalysisStatusRepositoryError("Invalid summary analysis owner metadata.") from None
                    if not owner_is_dead(process, identity):
                        continue
                    self.persist_on_connection(connection, AnalysisStatus.make(
                        camera, session, "summary_generation", f"summary-terminal:{run_id}",
                        status="INTERRUPTED", started_at=started,
                        completed_at=max(datetime.now(timezone.utc), started),
                        model_name=model, model_version=version,
                        reason="Owner process terminated before summary completion.",
                        metadata={"terminal": True, "run_id": run_id},
                    ))
                    recovered += 1
        return recovered

    async def persist(self, record: AnalysisStatus) -> None:
        if record.started_at < self._database.activation_time:
            raise AnalysisStatusRepositoryError("Analysis status is before activation.")
        try:
            operation = asyncio.create_task(asyncio.to_thread(self._persist, record))
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                await operation
                raise
        except psycopg.Error as error:
            raise AnalysisStatusRepositoryError(
                f"PostgreSQL analysis-status write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AnalysisStatusRepositoryError("PostgreSQL analysis-status store is unavailable.") from error

    def _persist(self, record: AnalysisStatus) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                self.persist_on_connection(connection, record)

    def persist_on_connection(self, connection, record: AnalysisStatus) -> None:
        if record.started_at < self._database.activation_time:
            raise AnalysisStatusRepositoryError("Analysis status is before activation.")
        row = connection.execute(
                    """
                    INSERT INTO analysis_status
                        (analysis_status_id, camera_id, session_id, component, status, started_at,
                         completed_at, model_name, model_version, frames_attempted, frames_processed,
                         reason, metadata_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (analysis_status_id) DO UPDATE
                        SET analysis_status_id = EXCLUDED.analysis_status_id
                      WHERE (analysis_status.camera_id, analysis_status.session_id,
                             analysis_status.component, analysis_status.status,
                             analysis_status.started_at, analysis_status.completed_at,
                             analysis_status.model_name, analysis_status.model_version,
                             analysis_status.frames_attempted, analysis_status.frames_processed,
                             analysis_status.reason, analysis_status.metadata_json)
                            IS NOT DISTINCT FROM
                            (EXCLUDED.camera_id, EXCLUDED.session_id, EXCLUDED.component,
                             EXCLUDED.status, EXCLUDED.started_at, EXCLUDED.completed_at,
                             EXCLUDED.model_name, EXCLUDED.model_version, EXCLUDED.frames_attempted,
                             EXCLUDED.frames_processed, EXCLUDED.reason, EXCLUDED.metadata_json)
                    RETURNING analysis_status_id
                    """,
                    (record.analysis_status_id, record.camera_id, record.session_id, record.component,
                     record.status, record.started_at, record.completed_at, record.model_name,
                     record.model_version, record.frames_attempted, record.frames_processed,
                     record.reason, Jsonb(record.metadata)),
        ).fetchone()
        if row is None:
            raise AnalysisStatusRepositoryError("Analysis status ID conflicts with existing evidence.")

    async def query(
        self, start_time: datetime, end_time: datetime, camera_id: UUID | None = None,
        session_id: UUID | None = None, limit: int = 1000,
    ) -> list[AnalysisStatus]:
        start_time = max(utc_timestamp(start_time, "start_time"), self._database.activation_time)
        end_time = utc_timestamp(end_time, "end_time")
        if end_time < start_time or not 1 <= limit <= 1000:
            raise ValueError("Invalid analysis status query range or limit.")
        try:
            return await asyncio.to_thread(self._query, start_time, end_time, camera_id, session_id, limit)
        except psycopg.Error as error:
            raise AnalysisStatusRepositoryError(
                f"PostgreSQL analysis-status query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise AnalysisStatusRepositoryError("PostgreSQL analysis-status store is unavailable.") from error

    def _query(self, start_time, end_time, camera_id, session_id, limit):
        with self._database.connection() as connection:
            rows = connection.execute(
                """
                SELECT analysis_status_id, camera_id, session_id, component, status, started_at,
                       completed_at, model_name, model_version, frames_attempted, frames_processed,
                       reason, metadata_json, created_at
                  FROM analysis_status
                 WHERE started_at >= %s AND started_at <= %s AND completed_at >= %s
                   AND (%s::uuid IS NULL OR camera_id = %s)
                   AND (%s::uuid IS NULL OR session_id = %s)
                 ORDER BY started_at DESC, analysis_status_id DESC
                 LIMIT %s
                """,
                (self._database.activation_time, end_time, start_time, camera_id, camera_id,
                 session_id, session_id, limit),
            ).fetchall()
        return [AnalysisStatus(*row) for row in rows]
