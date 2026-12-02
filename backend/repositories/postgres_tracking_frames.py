"""Atomic, idempotent PostgreSQL persistence for a tracked source frame."""

import asyncio

import psycopg

from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import RepositoryError, TrackingFrameRepository, TrackingFrameWrite
from repositories.postgres_events import EventRepositoryError, PostgresEventRepository
from repositories.postgres_tracking import (
    PostgresOccupancyRepository,
    PostgresTrackRepository,
    TrackingRepositoryError,
)
from repositories.tracking_frames import tracking_frame_fingerprint


class TrackingFrameRepositoryError(RepositoryError):
    """A tracking-frame transaction failed or conflicted with an earlier frame write."""


class PostgresTrackingFrameRepository(TrackingFrameRepository):
    def __init__(self, database: PostgresDatabase):
        self._database = database
        self._tracks = PostgresTrackRepository(database)
        self._occupancy = PostgresOccupancyRepository(database)
        self._events = PostgresEventRepository(database)

    async def persist_frame(self, frame: TrackingFrameWrite) -> None:
        if frame.event_time < self._database.activation_time:
            raise TrackingFrameRepositoryError("Tracking frame is before the configured activation time.")
        if any(track.started_at < self._database.activation_time for track in frame.tracks):
            raise TrackingFrameRepositoryError("Track is before the configured activation time.")
        if any(snapshot.event_time < self._database.activation_time for snapshot in frame.occupancy_snapshots):
            raise TrackingFrameRepositoryError("Occupancy record is before the configured activation time.")
        if any(event.event_time < self._database.activation_time for event in frame.events):
            raise TrackingFrameRepositoryError("Event is before the configured activation time.")
        try:
            await asyncio.to_thread(self._persist_frame, frame)
        except psycopg.Error as error:
            raise TrackingFrameRepositoryError(
                f"PostgreSQL tracking-frame transaction failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise TrackingFrameRepositoryError("PostgreSQL tracking store is unavailable.") from error
        except (EventRepositoryError, TrackingRepositoryError) as error:
            raise TrackingFrameRepositoryError(str(error)) from error

    def _persist_frame(self, frame: TrackingFrameWrite) -> None:
        fingerprint = tracking_frame_fingerprint(frame)
        with self._database.connection() as connection:
            with connection.transaction():
                inserted = connection.execute(
                    """
                    INSERT INTO tracking_frame_registry (
                        camera_id, session_id, source_frame_number, event_time, content_hash
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (camera_id, session_id, source_frame_number) DO NOTHING
                    RETURNING content_hash
                    """,
                    (
                        frame.camera_id,
                        frame.session_id,
                        frame.source_frame_number,
                        frame.event_time,
                        fingerprint,
                    ),
                ).fetchone()
                if inserted is None:
                    existing = connection.execute(
                        """
                        SELECT content_hash
                          FROM tracking_frame_registry
                         WHERE camera_id = %s AND session_id = %s AND source_frame_number = %s
                        """,
                        (frame.camera_id, frame.session_id, frame.source_frame_number),
                    ).fetchone()
                    if existing is None or existing[0] != fingerprint:
                        raise TrackingFrameRepositoryError(
                            "Source frame was replayed with different tracking results."
                        )
                    return

                self._tracks.upsert_on_connection(connection, frame.tracks)
                self._tracks.end_on_connection(
                    connection,
                    frame.camera_id,
                    frame.session_id,
                    frame.ended_track_ids,
                    frame.event_time,
                )
                self._occupancy.persist_on_connection(connection, frame.occupancy_snapshots)
                for event in frame.events:
                    self._events.persist_on_connection(connection, event)
