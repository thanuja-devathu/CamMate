import asyncio
import unittest
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

from services.tracking.models import (
    CrossingDirection,
    CrossingLine,
    OccupancySnapshot,
    TrackIdentity,
    TrackRecord,
    ZoneDefinition,
)
from repositories.interfaces import OccupancyQuery, TrackQuery
from repositories.postgres_cameras import PostgresCameraSessionRepository, CameraSessionRepositoryError
from repositories.postgres_tracking import (
    PostgresOccupancyRepository,
    PostgresTrackRepository,
    PostgresZoneRepository,
    TrackingRepositoryError,
)


UTC = timezone.utc
ACTIVATION = datetime(2026, 11, 28, tzinfo=UTC)


class Cursor:
    def __init__(self, rows=()):
        self.rows = list(rows)

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows


class Connection:
    def __init__(self):
        self.calls = []
        self.track_rows = []
        self.occupancy_rows = []
        self.zone_rows = []
        self.line_rows = []

    def transaction(self):
        return nullcontext(self)

    def execute(self, query, params=None):
        self.calls.append((query, params))
        if "INSERT INTO occupancy" in query:
            return Cursor([(params[0],)])
        if "FROM tracks WHERE" in query:
            return Cursor(self.track_rows)
        if "FROM occupancy" in query:
            return Cursor(self.occupancy_rows)
        if "FROM zones WHERE" in query:
            return Cursor(self.zone_rows)
        if "FROM crossing_lines WHERE" in query:
            return Cursor(self.line_rows)
        return Cursor()


class Database:
    def __init__(self):
        self.connection_value = Connection()
        self.activation_time = ACTIVATION
        self.deployment_id = uuid4()

    @contextmanager
    def connection(self):
        yield self.connection_value


class PostgresTrackingRepositoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.database = Database()
        self.camera_id = uuid4()
        self.session_id = uuid4()
        self.zone_id = uuid4()

    async def test_track_upsert_and_query_are_camera_session_scoped_and_activation_bounded(self):
        repository = PostgresTrackRepository(self.database)
        identity = TrackIdentity(self.camera_id, self.session_id, 12)
        started = ACTIVATION + timedelta(seconds=1)
        record = TrackRecord(identity, started, started + timedelta(seconds=2))

        await repository.upsert_tracks((record,))
        self.assertIn("ON CONFLICT (camera_id, session_id, track_id)", self.database.connection_value.calls[0][0])
        self.assertEqual(self.database.connection_value.calls[0][1][:3], (self.camera_id, self.session_id, 12))

        self.database.connection_value.track_rows = [
            (self.camera_id, self.session_id, 12, started, started + timedelta(seconds=2), None)
        ]
        result = await repository.query_tracks(
            TrackQuery(
                camera_id=self.camera_id,
                start_time=ACTIVATION - timedelta(days=1),
            )
        )
        self.assertEqual(result, [record])
        query, params = self.database.connection_value.calls[-1]
        self.assertIn("started_at >= %s", query)
        self.assertIn("last_seen >= %s", query)
        self.assertEqual(params[1], ACTIVATION)
        self.assertEqual(params[2], ACTIVATION)

    async def test_track_writes_before_activation_fail_closed(self):
        repository = PostgresTrackRepository(self.database)
        old_time = ACTIVATION - timedelta(microseconds=1)
        record = TrackRecord(TrackIdentity(self.camera_id, self.session_id, 1), old_time, old_time)

        with self.assertRaisesRegex(TrackingRepositoryError, "activation time"):
            await repository.upsert_tracks((record,))
        self.assertEqual(self.database.connection_value.calls, [])

    async def test_occupancy_snapshots_keep_zone_and_utc_timestamps_and_query_boundary(self):
        repository = PostgresOccupancyRepository(self.database)
        event_time = ACTIVATION + timedelta(seconds=3)
        snapshot = OccupancySnapshot(
            uuid4(),
            self.camera_id,
            self.session_id,
            self.zone_id,
            event_time,
            event_time + timedelta(milliseconds=10),
            3,
            4,
            1,
        )
        await repository.persist_snapshots((snapshot,))
        insert = self.database.connection_value.calls[-1]
        self.assertIn("zone_id", insert[0])
        self.assertEqual(insert[1][5], self.zone_id)

        self.database.connection_value.occupancy_rows = [
            (
                snapshot.occupancy_id,
                self.camera_id,
                self.session_id,
                self.zone_id,
                event_time,
                snapshot.created_at,
                3,
                4,
                1,
            )
        ]
        result = await repository.query_snapshots(
            OccupancyQuery(
                camera_id=self.camera_id,
                zone_id=self.zone_id,
                start_time=ACTIVATION - timedelta(days=3),
            )
        )
        self.assertEqual(result, [snapshot])
        query, params = self.database.connection_value.calls[-1]
        self.assertIn("event_time >= %s", query)
        self.assertEqual(params[0], ACTIVATION)
        self.assertEqual(params[3], ACTIVATION)

    async def test_current_occupancy_uses_only_latest_active_post_activation_snapshots(self):
        repository = PostgresOccupancyRepository(self.database)
        snapshot_time = ACTIVATION + timedelta(minutes=5)
        snapshot = OccupancySnapshot(
            uuid4(),
            self.camera_id,
            self.session_id,
            self.zone_id,
            snapshot_time,
            snapshot_time,
            4,
            5,
            1,
        )
        self.database.connection_value.occupancy_rows = [
            (
                snapshot.occupancy_id,
                self.camera_id,
                self.session_id,
                self.zone_id,
                snapshot_time,
                snapshot_time,
                4,
                5,
                1,
            )
        ]
        result = await repository.current_snapshots(self.camera_id)

        self.assertEqual(result, [snapshot])
        query, params = self.database.connection_value.calls[-1]
        self.assertIn("DISTINCT ON (o.camera_id, o.session_id, o.zone_id)", query)
        self.assertIn("s.ended_at IS NULL", query)
        self.assertIn("o.event_time DESC, o.created_at DESC", query)
        self.assertEqual(params, [ACTIVATION, self.camera_id])

    async def test_zone_repository_round_trips_normalized_polygons_and_lines(self):
        repository = PostgresZoneRepository(self.database)
        zone = ZoneDefinition(
            self.zone_id,
            "Lobby",
            ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9)),
            initial_occupancy=2,
            loitering_seconds=30,
            crowd_threshold=5,
            restricted=True,
        )
        line = CrossingLine(uuid4(), self.zone_id, (0.5, 0.0), (0.5, 1.0))
        await repository.save_zone(self.camera_id, zone)
        await repository.save_line(self.camera_id, line)
        self.assertIn("ON CONFLICT (camera_id, zone_id)", self.database.connection_value.calls[-2][0])
        self.assertIn("ON CONFLICT (camera_id, line_id)", self.database.connection_value.calls[-1][0])

        self.database.connection_value.zone_rows = [
            (zone.zone_id, zone.name, [list(point) for point in zone.polygon], 2, 30, 5, True)
        ]
        self.database.connection_value.line_rows = [
            (
                line.line_id,
                str(line.line_id),
                line.zone_id,
                list(line.start),
                list(line.end),
                line.enter_direction.value,
                None,
            )
        ]
        zones, lines = await repository.list_configuration(self.camera_id)
        self.assertEqual(zones, (zone,))
        self.assertEqual(lines, (line,))


class PostgresCameraSessionRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_creation_and_end_are_camera_scoped_and_utc(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)
        camera_id, session_id = uuid4(), uuid4()
        offset = timezone(timedelta(hours=5, minutes=30))
        started = ACTIVATION.astimezone(offset) + timedelta(seconds=1)
        ended = started + timedelta(seconds=10)

        await repository.start_session(camera_id, session_id, started)
        start_params = database.connection_value.calls[-1][1]
        self.assertEqual(start_params[:3], (session_id, camera_id, started.astimezone(UTC)))
        self.assertEqual(start_params[4], database.deployment_id)
        self.assertIn("pg_advisory_xact_lock", database.connection_value.calls[0][0])

        def finish(query, params=None):
            database.connection_value.calls.append((query, params))
            return Cursor((session_id,))

        database.connection_value.execute = finish
        await repository.end_session(camera_id, session_id, ended)
        self.assertIn("ended_at IS NULL", database.connection_value.calls[-1][0])
        self.assertEqual(database.connection_value.calls[-1][1][0], ended.astimezone(UTC))

    async def test_session_start_before_activation_is_rejected(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)

        with self.assertRaisesRegex(CameraSessionRepositoryError, "activation time"):
            await repository.start_session(
                uuid4(),
                uuid4(),
                ACTIVATION - timedelta(microseconds=1),
            )
        self.assertEqual(database.connection_value.calls, [])

    async def test_unidentifiable_open_session_is_never_recovered(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)
        connection = database.connection_value
        original_execute = connection.execute
        old_session = uuid4()

        def execute(query, params=None):
            if "FOR UPDATE" in query:
                return Cursor([(old_session, None, None, None, None, None, None)])
            return original_execute(query, params)

        with patch.object(connection, "execute", side_effect=execute):
            with self.assertRaisesRegex(CameraSessionRepositoryError, "unidentifiable owner"):
                await repository.start_session(uuid4(), uuid4(), ACTIVATION + timedelta(seconds=1))
        self.assertFalse(any("UPDATE camera_sessions" in call[0] for call in connection.calls))

    async def test_dead_owned_session_is_interrupted_before_replacement_in_transaction(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)
        connection = database.connection_value
        original_execute = connection.execute
        old_session, new_session, camera = uuid4(), uuid4(), uuid4()
        identity = repository._identity
        row = (old_session, uuid4(), database.deployment_id, identity.boot_id,
               identity.pid_namespace, identity.pid, identity.process_start)

        def execute(query, params=None):
            if "FOR UPDATE" in query:
                connection.calls.append((query, params))
                return Cursor([row])
            return original_execute(query, params)

        with patch.object(connection, "execute", side_effect=execute), \
                patch("repositories.postgres_cameras.owner_is_dead", return_value=True):
            await repository.start_session(camera, new_session, ACTIVATION + timedelta(seconds=1))

        queries = [query for query, _ in connection.calls]
        self.assertIn("pg_advisory_xact_lock", queries[0])
        self.assertIn("ended_at IS NOT NULL", queries[1])
        self.assertIn("FOR UPDATE", queries[2])
        self.assertIn("INTERRUPTED", queries[3])
        self.assertIn("FROM analysis_status AS started", queries[4])
        self.assertIn("INSERT INTO camera_sessions", queries[5])
        self.assertEqual(connection.calls[3][1], (camera, old_session))
        self.assertEqual(connection.calls[5][1][0], new_session)

    async def test_healthy_owner_is_not_interrupted(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)
        connection = database.connection_value
        original_execute = connection.execute
        identity = repository._identity
        row = (uuid4(), uuid4(), database.deployment_id, identity.boot_id,
               identity.pid_namespace, identity.pid, identity.process_start)

        def execute(query, params=None):
            if "FOR UPDATE" in query:
                return Cursor([row])
            return original_execute(query, params)

        with patch.object(connection, "execute", side_effect=execute):
            with self.assertRaisesRegex(CameraSessionRepositoryError, "active or unidentifiable"):
                await repository.start_session(uuid4(), uuid4(), ACTIVATION + timedelta(seconds=1))
        self.assertFalse(any("UPDATE camera_sessions" in query for query, _ in connection.calls))

    async def test_startup_recovers_dead_owner_without_starting_new_session(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)
        connection = database.connection_value
        original_execute = connection.execute
        identity = repository._identity
        camera, old_session = uuid4(), uuid4()
        row = (old_session, uuid4(), database.deployment_id, identity.boot_id,
               identity.pid_namespace, identity.pid, identity.process_start)

        def execute(query, params=None):
            if "FOR UPDATE" in query:
                connection.calls.append((query, params))
                return Cursor([row])
            return original_execute(query, params)

        with patch.object(connection, "execute", side_effect=execute), \
                patch("repositories.postgres_cameras.owner_is_dead", return_value=True):
            await repository.recover_stale_sessions(camera)
        queries = [query for query, _ in connection.calls]
        self.assertIn("pg_advisory_xact_lock", queries[0])
        self.assertTrue(any("UPDATE camera_sessions" in query and "INTERRUPTED" in query for query in queries))
        self.assertFalse(any("INSERT INTO camera_sessions" in query for query in queries))

    def test_interrupted_started_analysis_is_finalized_with_recorded_frame_counts(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)
        camera, session = uuid4(), uuid4()
        connection = database.connection_value
        connection.execute = lambda query, params: Cursor([
            ("weapon_analysis", ACTIVATION, "test-model", "v1", 3, 2),
        ])
        with patch("repositories.postgres_cameras.PostgresAnalysisStatusRepository") as statuses:
            repository._close_interrupted_analysis(connection, camera, session)
        stored = statuses.return_value.persist_on_connection.call_args.args[1]
        self.assertEqual((stored.status, stored.frames_attempted, stored.frames_processed), ("INTERRUPTED", 3, 2))
        self.assertTrue(stored.metadata["terminal"])
        self.assertEqual(stored.session_id, session)

    def test_closed_session_analysis_is_recovered_only_for_dead_owner(self):
        database = Database()
        repository = PostgresCameraSessionRepository(database)
        dead, live, camera = uuid4(), uuid4(), uuid4()
        identity = repository._identity
        rows = [
            (session, uuid4(), database.deployment_id, identity.boot_id,
             identity.pid_namespace, identity.pid, identity.process_start)
            for session in (dead, live)
        ]
        connection = database.connection_value
        connection.execute = lambda query, params: Cursor(rows)
        with patch("repositories.postgres_cameras.session_is_recoverable", side_effect=[True, False]), \
                patch.object(repository, "_close_interrupted_analysis") as close:
            repository._recover_closed_analysis(connection, camera, identity)
        close.assert_called_once_with(connection, camera, dead)

    async def test_cancellation_waits_for_inflight_session_start(self):
        repository = PostgresCameraSessionRepository(Database())
        started = asyncio.Event()
        release = asyncio.Event()

        async def operation(*args):
            started.set()
            await release.wait()

        with patch("repositories.postgres_cameras.asyncio.to_thread", side_effect=operation):
            task = asyncio.create_task(repository.start_session(
                uuid4(), uuid4(), ACTIVATION + timedelta(seconds=1),
            ))
            await started.wait()
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task


if __name__ == "__main__":
    unittest.main()
