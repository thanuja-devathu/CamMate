"""Transactional retention for PostgreSQL history only."""

import asyncio
import logging
from contextlib import contextmanager

import psycopg

from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import (
    RepositoryError,
    RetentionCutoffs,
    RetentionRepository,
    RetentionResult,
)
from services.history.snapshot_cleanup import SnapshotCleanupError, SnapshotReference

log = logging.getLogger("retention")


class RetentionRepositoryError(RepositoryError):
    """Retention could not count or delete expired records."""


class PostgresSnapshotReferenceRepository:
    """Lock and update snapshot references without deleting their history."""

    def __init__(self, database: PostgresDatabase):
        self._database = database

    @contextmanager
    def transaction(self):
        try:
            with self._database.connection() as connection:
                with connection.transaction():
                    connection.execute("LOCK TABLE alerts IN SHARE ROW EXCLUSIVE MODE")
                    connection.execute("LOCK TABLE events IN SHARE ROW EXCLUSIVE MODE")
                    face_exists = connection.execute(
                        "SELECT to_regclass('public.face_matches')"
                    ).fetchone()[0] is not None
                    if face_exists:
                        connection.execute("LOCK TABLE face_matches IN SHARE ROW EXCLUSIVE MODE")
                    yield _SnapshotTransaction(connection, face_exists)
        except psycopg.Error as error:
            raise SnapshotCleanupError(
                f"PostgreSQL snapshot cleanup failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise SnapshotCleanupError("PostgreSQL snapshot store is unavailable.") from error


class _SnapshotTransaction:
    def __init__(self, connection, face_exists):
        self._connection = connection
        self._face_exists = face_exists

    def references(self):
        rows = list(self._connection.execute(
            """SELECT events.snapshot_path, events.event_time,
                      ((sessions.session_id IS NOT NULL AND sessions.ended_at IS NULL)
                       OR EXISTS (SELECT 1 FROM alerts
                                   WHERE alerts.event_id = events.event_id
                                     AND alerts.event_event_time = events.event_time))
                 FROM events LEFT JOIN camera_sessions AS sessions
                   ON sessions.camera_id = events.camera_id AND sessions.session_id = events.session_id
                WHERE events.snapshot_path IS NOT NULL"""
        ).fetchall())
        if self._face_exists:
            rows.extend(self._connection.execute(
                """SELECT matches.snapshot_path, matches.event_time,
                          (sessions.session_id IS NOT NULL AND sessions.ended_at IS NULL)
                     FROM face_matches AS matches LEFT JOIN camera_sessions AS sessions
                       ON sessions.camera_id = matches.camera_id AND sessions.session_id = matches.session_id
                    WHERE matches.snapshot_path IS NOT NULL"""
            ).fetchall())
        return [SnapshotReference(path, event_time, active) for path, event_time, active in rows]

    def clear_expired(self, paths, activation, cutoff):
        count = self._connection.execute(
            """UPDATE events SET snapshot_path = NULL
                 WHERE snapshot_path = ANY(%s) AND event_time >= %s AND event_time < %s
                   AND NOT EXISTS (
                       SELECT 1 FROM camera_sessions AS sessions
                        WHERE sessions.camera_id = events.camera_id AND sessions.session_id = events.session_id
                          AND sessions.ended_at IS NULL
                   )
                   AND NOT EXISTS (
                       SELECT 1 FROM alerts WHERE alerts.event_id = events.event_id
                         AND alerts.event_event_time = events.event_time
                   )""",
            (list(paths), activation, cutoff),
        ).rowcount
        if self._face_exists:
            count += self._connection.execute(
                """UPDATE face_matches SET snapshot_path = NULL
                     WHERE snapshot_path = ANY(%s) AND event_time >= %s AND event_time < %s
                       AND NOT EXISTS (
                           SELECT 1 FROM camera_sessions AS sessions
                            WHERE sessions.camera_id = face_matches.camera_id
                              AND sessions.session_id = face_matches.session_id AND sessions.ended_at IS NULL
                       )""",
                (list(paths), activation, cutoff),
            ).rowcount
        return count


class PostgresRetentionRepository(RetentionRepository):
    def __init__(self, database: PostgresDatabase):
        self._database = database

    async def apply_retention(
        self,
        cutoffs: RetentionCutoffs,
        dry_run: bool,
    ) -> RetentionResult:
        if cutoffs.activation_time != self._database.activation_time:
            raise RetentionRepositoryError("Retention activation time does not match the database configuration.")
        try:
            return await asyncio.to_thread(self._apply_retention, cutoffs, dry_run)
        except psycopg.Error as error:
            raise RetentionRepositoryError(
                f"PostgreSQL retention failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise RetentionRepositoryError("PostgreSQL history store is unavailable.") from error

    def _apply_retention(self, cutoffs: RetentionCutoffs, dry_run: bool) -> RetentionResult:
        counts = {}
        with self._database.connection() as connection:
            with connection.transaction():
                face_table_exists = connection.execute(
                    "SELECT to_regclass('public.face_matches')"
                ).fetchone()[0] is not None
                if not face_table_exists:
                    log.warning("Face retention skipped: face_matches table is not installed.")
                if dry_run:
                    queries = {
                        "alerts": (
                            "SELECT count(*) FROM alerts WHERE "
                            "(event_time >= %s AND event_time < %s) OR "
                            "(event_event_time >= %s AND event_event_time < %s)",
                            (cutoffs.activation_time, cutoffs.event_cutoff,
                             cutoffs.activation_time, cutoffs.event_cutoff),
                        ),
                        "events": (
                            "SELECT count(*) FROM events WHERE event_time >= %s AND event_time < %s",
                            (cutoffs.activation_time, cutoffs.event_cutoff),
                        ),
                        "occupancy_snapshots": (
                            "SELECT count(*) FROM occupancy WHERE event_time >= %s AND event_time < %s",
                            (cutoffs.activation_time, cutoffs.snapshot_cutoff),
                        ),
                        "tracks": (
                            """
                            SELECT count(*) FROM tracks
                             WHERE started_at >= %s AND ended_at IS NOT NULL
                               AND ended_at < %s
                            """,
                            (cutoffs.activation_time, cutoffs.track_cutoff),
                        ),
                        "tracking_frames": (
                            """
                            SELECT count(*)
                              FROM tracking_frame_registry AS frames
                              JOIN camera_sessions AS sessions
                                ON sessions.camera_id = frames.camera_id
                               AND sessions.session_id = frames.session_id
                             WHERE sessions.ended_at IS NOT NULL
                               AND frames.event_time >= %s AND frames.event_time < %s
                            """,
                            (cutoffs.activation_time, cutoffs.track_cutoff),
                        ),
                        "summaries": (
                            "SELECT count(*) FROM summaries WHERE generated_at >= %s AND generated_at < %s",
                            (cutoffs.activation_time, cutoffs.summary_cutoff),
                        ),
                        "analysis_status": (
                            """
                            SELECT count(*) FROM analysis_status AS evidence
                              JOIN camera_sessions AS sessions
                                ON sessions.camera_id = evidence.camera_id
                               AND sessions.session_id = evidence.session_id
                             WHERE sessions.ended_at IS NOT NULL AND evidence.started_at >= %s
                               AND evidence.completed_at < %s
                            """,
                            (cutoffs.activation_time, cutoffs.track_cutoff),
                        ),
                    }
                    if face_table_exists:
                        queries["face_matches"] = (
                            "SELECT count(*) FROM face_matches WHERE event_time >= %s AND event_time < %s",
                            (cutoffs.activation_time, cutoffs.face_cutoff),
                        )
                    else:
                        counts["face_matches"] = 0
                    for name, (statement, params) in queries.items():
                        counts[name] = connection.execute(statement, params).fetchone()[0]
                    counts["alert_id_registry"] = counts["alerts"]
                    counts["event_id_registry"] = counts["events"]
                else:
                    row = connection.execute(
                        """
                        WITH expired_alerts AS (
                            DELETE FROM alerts
                             WHERE (event_time >= %s AND event_time < %s)
                                OR (event_event_time >= %s AND event_event_time < %s)
                            RETURNING alert_id, event_time
                        ),
                        deleted_alert_registries AS (
                            DELETE FROM alert_id_registry AS registries
                             USING expired_alerts
                             WHERE registries.alert_id = expired_alerts.alert_id
                               AND registries.event_time = expired_alerts.event_time
                            RETURNING registries.alert_id
                        )
                        SELECT
                            (SELECT count(*) FROM expired_alerts),
                            (SELECT count(*) FROM deleted_alert_registries)
                        """,
                        (
                            cutoffs.activation_time,
                            cutoffs.event_cutoff,
                            cutoffs.activation_time,
                            cutoffs.event_cutoff,
                        ),
                    ).fetchone()
                    counts["alerts"], counts["alert_id_registry"] = row
                    row = connection.execute(
                        """
                        WITH expired_events AS (
                            DELETE FROM events
                             WHERE event_time >= %s AND event_time < %s
                            RETURNING event_id, event_time
                        ),
                        deleted_event_registries AS (
                            DELETE FROM event_id_registry AS registries
                             USING expired_events
                             WHERE registries.event_id = expired_events.event_id
                               AND registries.event_time = expired_events.event_time
                            RETURNING registries.event_id
                        )
                        SELECT
                            (SELECT count(*) FROM expired_events),
                            (SELECT count(*) FROM deleted_event_registries)
                        """,
                        (cutoffs.activation_time, cutoffs.event_cutoff),
                    ).fetchone()
                    counts["events"], counts["event_id_registry"] = row
                    deletes = {
                        "occupancy_snapshots": (
                            "DELETE FROM occupancy WHERE event_time >= %s AND event_time < %s",
                            (cutoffs.activation_time, cutoffs.snapshot_cutoff),
                        ),
                        "tracks": (
                            """
                            DELETE FROM tracks
                             WHERE started_at >= %s AND ended_at IS NOT NULL
                               AND ended_at < %s
                            """,
                            (cutoffs.activation_time, cutoffs.track_cutoff),
                        ),
                        "tracking_frames": (
                            """
                            DELETE FROM tracking_frame_registry AS frames
                             USING camera_sessions AS sessions
                             WHERE sessions.camera_id = frames.camera_id
                               AND sessions.session_id = frames.session_id
                               AND sessions.ended_at IS NOT NULL
                               AND frames.event_time >= %s AND frames.event_time < %s
                            """,
                            (cutoffs.activation_time, cutoffs.track_cutoff),
                        ),
                        "summaries": (
                            "DELETE FROM summaries WHERE generated_at >= %s AND generated_at < %s",
                            (cutoffs.activation_time, cutoffs.summary_cutoff),
                        ),
                        "analysis_status": (
                            """
                            DELETE FROM analysis_status AS evidence USING camera_sessions AS sessions
                             WHERE sessions.camera_id = evidence.camera_id
                               AND sessions.session_id = evidence.session_id
                               AND sessions.ended_at IS NOT NULL AND evidence.started_at >= %s
                               AND evidence.completed_at < %s
                            """,
                            (cutoffs.activation_time, cutoffs.track_cutoff),
                        ),
                    }
                    if face_table_exists:
                        deletes["face_matches"] = (
                            "DELETE FROM face_matches WHERE event_time >= %s AND event_time < %s",
                            (cutoffs.activation_time, cutoffs.face_cutoff),
                        )
                    else:
                        counts["face_matches"] = 0
                    for name, (statement, params) in deletes.items():
                        counts[name] = connection.execute(statement, params).rowcount
        return RetentionResult(dry_run=dry_run, affected_rows=counts)
