"""PostgreSQL persistence for stable camera-session lifecycle records."""

import asyncio
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import psycopg

from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import RepositoryError
from repositories.postgres_analysis_status import PostgresAnalysisStatusRepository
from services.history.analysis_status import AnalysisStatus
from services.tracking.models import utc_timestamp


class CameraSessionRepositoryError(RepositoryError):
    """Camera-session persistence failed or the requested transition was invalid."""


@dataclass(frozen=True)
class ProcessIdentity:
    boot_id: UUID
    pid_namespace: int
    pid: int
    process_start: int


def _process_stat(pid: int) -> tuple[str, int]:
    data = Path(f"/proc/{pid}/stat").read_text()
    fields = data[data.rfind(")") + 2:].split()
    return fields[0], int(fields[19])


def current_process_identity() -> ProcessIdentity:
    try:
        return ProcessIdentity(
            UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip()),
            os.stat("/proc/self/ns/pid").st_ino,
            os.getpid(),
            _process_stat(os.getpid())[1],
        )
    except (OSError, ValueError, IndexError) as error:
        raise CameraSessionRepositoryError("Cannot establish reliable camera-session process identity.") from error


def owner_is_dead(owner: ProcessIdentity, local: ProcessIdentity) -> bool:
    if owner.boot_id != local.boot_id or owner.pid_namespace != local.pid_namespace or owner.pid <= 1:
        return False
    try:
        os.kill(owner.pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        state, start = _process_stat(owner.pid)
    except (OSError, ValueError, IndexError):
        return False
    return state == "Z" or start != owner.process_start


def session_is_recoverable(row, deployment_id: UUID, identity: ProcessIdentity) -> bool:
    _, instance_id, owner_deployment, boot_id, namespace, pid, process_start = row
    return (
        owner_deployment == deployment_id
        and all(value is not None for value in (instance_id, boot_id, namespace, pid, process_start))
        and owner_is_dead(ProcessIdentity(boot_id, namespace, pid, process_start), identity)
    )


class PostgresCameraSessionRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database
        self._instance_id = uuid4()
        self._identity = current_process_identity()

    def _identity_for_process(self) -> ProcessIdentity:
        if self._identity.pid != os.getpid():
            self._identity = current_process_identity()
            self._instance_id = uuid4()
        return self._identity

    async def start_session(
        self,
        camera_id: UUID,
        session_id: UUID,
        started_at: datetime,
    ) -> None:
        started_at = utc_timestamp(started_at, "started_at")
        if started_at < self._database.activation_time:
            raise CameraSessionRepositoryError("Camera session is before the configured activation time.")
        try:
            operation = asyncio.create_task(asyncio.to_thread(self._start_session, camera_id, session_id, started_at))
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                await operation
                raise
        except psycopg.Error as error:
            raise CameraSessionRepositoryError(
                f"PostgreSQL camera-session write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise CameraSessionRepositoryError("PostgreSQL camera-session store is unavailable.") from error

    def _start_session(self, camera_id: UUID, session_id: UUID, started_at: datetime) -> None:
        identity = self._identity_for_process()
        with self._database.connection() as connection:
            with connection.transaction():
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"cammate-camera-session:{camera_id}",),
                )
                if self._recover_sessions(connection, camera_id, identity, session_id):
                    return
                connection.execute(
                    """
                    INSERT INTO camera_sessions
                        (session_id, camera_id, started_at, application_instance_id, deployment_id,
                         owner_boot_id, owner_pid_namespace, owner_pid, owner_process_start, heartbeat_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    """,
                    (session_id, camera_id, started_at, self._instance_id, self._database.deployment_id,
                     identity.boot_id, identity.pid_namespace, identity.pid, identity.process_start),
                )

    async def recover_stale_sessions(self, camera_id: UUID) -> None:
        try:
            operation = asyncio.create_task(asyncio.to_thread(self._recover_stale_sessions, camera_id))
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                await operation
                raise
        except psycopg.Error as error:
            raise CameraSessionRepositoryError(
                f"PostgreSQL camera-session recovery failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise CameraSessionRepositoryError("PostgreSQL camera-session store is unavailable.") from error

    def _recover_stale_sessions(self, camera_id: UUID) -> None:
        identity = self._identity_for_process()
        with self._database.connection() as connection:
            with connection.transaction():
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"cammate-camera-session:{camera_id}",),
                )
                self._recover_sessions(connection, camera_id, identity)

    def _recover_sessions(self, connection, camera_id: UUID, identity: ProcessIdentity,
                          session_id: UUID | None = None) -> bool:
        self._recover_closed_analysis(connection, camera_id, identity)
        existing = connection.execute(
            """
            SELECT session_id, application_instance_id, deployment_id, owner_boot_id,
                   owner_pid_namespace, owner_pid, owner_process_start
              FROM camera_sessions
             WHERE camera_id = %s AND ended_at IS NULL
             FOR UPDATE
            """,
            (camera_id,),
        ).fetchone()
        if not existing:
            return False
        old_id, instance_id, *_ = existing
        if old_id == session_id and instance_id == self._instance_id:
            return True
        if not session_is_recoverable(existing, self._database.deployment_id, identity):
            raise CameraSessionRepositoryError(
                "Open camera session has an active or unidentifiable owner; refusing recovery."
            )
        connection.execute(
            """
            UPDATE camera_sessions
               SET session_status = 'INTERRUPTED',
                   ended_at = GREATEST(started_at, now()),
                   interruption_reason = 'owner process terminated'
             WHERE camera_id = %s AND session_id = %s AND ended_at IS NULL
            """,
            (camera_id, old_id),
        )
        self._close_interrupted_analysis(connection, camera_id, old_id)
        return False

    def _recover_closed_analysis(self, connection, camera_id: UUID, identity: ProcessIdentity) -> None:
        rows = connection.execute(
            """
            SELECT sessions.session_id, sessions.application_instance_id, sessions.deployment_id,
                   sessions.owner_boot_id, sessions.owner_pid_namespace, sessions.owner_pid,
                   sessions.owner_process_start
              FROM camera_sessions AS sessions
             WHERE sessions.camera_id = %s AND sessions.ended_at IS NOT NULL
               AND sessions.deployment_id = %s
               AND EXISTS (
                   SELECT 1 FROM analysis_status AS started
                    WHERE started.camera_id = sessions.camera_id
                      AND started.session_id = sessions.session_id
                      AND started.metadata_json ->> 'state' = 'started'
                      AND started.component <> 'summary_generation'
                      AND NOT EXISTS (
                          SELECT 1 FROM analysis_status AS terminal
                           WHERE terminal.camera_id = started.camera_id
                             AND terminal.session_id = started.session_id
                             AND terminal.component = started.component
                             AND terminal.metadata_json ->> 'terminal' = 'true'
                      )
               )
            """,
            (camera_id, self._database.deployment_id),
        ).fetchall()
        for row in rows:
            if session_is_recoverable(row, self._database.deployment_id, identity):
                self._close_interrupted_analysis(connection, camera_id, row[0])

    def _close_interrupted_analysis(self, connection, camera_id: UUID, session_id: UUID) -> None:
        rows = connection.execute(
            """
            SELECT started.component, started.started_at, started.model_name, started.model_version,
                   COALESCE(sum(samples.frames_attempted), 0), COALESCE(sum(samples.frames_processed), 0)
              FROM analysis_status AS started
              LEFT JOIN analysis_status AS samples
                ON samples.camera_id = started.camera_id AND samples.session_id = started.session_id
               AND samples.component = started.component
               AND samples.metadata_json ->> 'coverage' = 'sampled_frame'
             WHERE started.camera_id = %s AND started.session_id = %s
               AND started.metadata_json ->> 'state' = 'started'
               AND started.component <> 'summary_generation'
               AND NOT EXISTS (
                   SELECT 1 FROM analysis_status AS terminal
                    WHERE terminal.camera_id = started.camera_id
                      AND terminal.session_id = started.session_id
                      AND terminal.component = started.component
                      AND terminal.metadata_json ->> 'terminal' = 'true'
               )
             GROUP BY started.component, started.started_at, started.model_name, started.model_version
            """,
            (camera_id, session_id),
        ).fetchall()
        statuses = PostgresAnalysisStatusRepository(self._database)
        for component, started_at, model, version, attempted, processed in rows:
            statuses.persist_on_connection(connection, AnalysisStatus.make(
                camera_id, session_id, component, "interrupted",
                status="INTERRUPTED", started_at=started_at,
                completed_at=max(datetime.now(timezone.utc), started_at),
                model_name=model, model_version=version,
                frames_attempted=attempted, frames_processed=processed,
                reason="Owner process terminated before analysis finished.",
                metadata={"terminal": True, "interrupted": True},
            ))

    async def heartbeat(self, camera_id: UUID, session_id: UUID) -> None:
        try:
            await asyncio.to_thread(self._heartbeat, camera_id, session_id)
        except psycopg.Error as error:
            raise CameraSessionRepositoryError(
                f"PostgreSQL camera-session heartbeat failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise CameraSessionRepositoryError("PostgreSQL camera-session store is unavailable.") from error

    def _heartbeat(self, camera_id: UUID, session_id: UUID) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                updated = connection.execute(
                    """
                    UPDATE camera_sessions SET heartbeat_at = now()
                     WHERE camera_id = %s AND session_id = %s
                       AND application_instance_id = %s AND ended_at IS NULL
                    RETURNING session_id
                    """,
                    (camera_id, session_id, self._instance_id),
                ).fetchone()
                if updated is None:
                    raise CameraSessionRepositoryError("Camera-session ownership was lost.")

    async def abandon_pending(self, camera_id: UUID, session_id: UUID) -> None:
        try:
            await asyncio.to_thread(self._abandon_pending, camera_id, session_id)
        except psycopg.Error as error:
            raise CameraSessionRepositoryError(
                f"PostgreSQL pending camera-session update failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise CameraSessionRepositoryError("PostgreSQL camera-session store is unavailable.") from error

    def _abandon_pending(self, camera_id: UUID, session_id: UUID) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"cammate-camera-session:{camera_id}",),
                )
                connection.execute(
                    """
                    UPDATE camera_sessions
                       SET ended_at = GREATEST(started_at, now()), session_status = 'CLOSED'
                     WHERE camera_id = %s AND session_id = %s
                       AND application_instance_id = %s AND ended_at IS NULL
                    """,
                    (camera_id, session_id, self._instance_id),
                )

    async def end_session(
        self,
        camera_id: UUID,
        session_id: UUID,
        ended_at: datetime,
    ) -> None:
        ended_at = utc_timestamp(ended_at, "ended_at")
        if ended_at < self._database.activation_time:
            raise CameraSessionRepositoryError("Camera-session end is before the configured activation time.")
        try:
            await asyncio.to_thread(self._end_session, camera_id, session_id, ended_at)
        except psycopg.Error as error:
            raise CameraSessionRepositoryError(
                f"PostgreSQL camera-session update failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise CameraSessionRepositoryError("PostgreSQL camera-session store is unavailable.") from error

    def _end_session(self, camera_id: UUID, session_id: UUID, ended_at: datetime) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                ended = connection.execute(
                    """
                    UPDATE camera_sessions
                       SET ended_at = %s, session_status = 'CLOSED'
                     WHERE camera_id = %s AND session_id = %s
                       AND ended_at IS NULL AND started_at <= %s AND application_instance_id = %s
                    RETURNING session_id
                    """,
                    (ended_at, camera_id, session_id, ended_at, self._instance_id),
                ).fetchone()
                if ended is None:
                    exists = connection.execute(
                        """
                        SELECT session_id
                          FROM camera_sessions
                         WHERE camera_id = %s AND session_id = %s AND ended_at = %s
                           AND application_instance_id = %s AND session_status = 'CLOSED'
                        """,
                        (camera_id, session_id, ended_at, self._instance_id),
                    ).fetchone()
                    if exists is None:
                        raise CameraSessionRepositoryError("No matching active camera session.")
