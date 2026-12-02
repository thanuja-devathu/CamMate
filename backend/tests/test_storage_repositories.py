import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.events import EventEnvelope, EventType
from repositories.interfaces import RetentionCutoffs, TrackingFrameWrite
from repositories.postgres_retention import PostgresRetentionRepository
from repositories.postgres_tracking_frames import (
    PostgresTrackingFrameRepository,
    TrackingFrameRepositoryError,
)
from services.history.models import SummaryRecord
from services.tracking.models import OccupancySnapshot, TrackIdentity, TrackRecord


UTC = timezone.utc
ACTIVATION = datetime(2026, 11, 28, tzinfo=UTC)


class Cursor:
    def __init__(self, row=None, rowcount=0, rows=()):
        self.row = row
        self.rowcount = rowcount
        self.rows = list(rows)

    def fetchone(self):
        return self.row

    def fetchall(self):
        return self.rows


class Transaction:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        self.connection.transaction_count += 1
        self.connection.in_transaction = True
        return self.connection

    def __exit__(self, exc_type, exc_value, traceback):
        self.connection.in_transaction = False
        self.connection.transaction_outcomes.append(exc_type is None)


class RecordingConnection:
    def __init__(self):
        self.calls = []
        self.in_transaction = False
        self.transaction_count = 0
        self.transaction_outcomes = []
        self.frame_registry = {}
        self.event_registry = {}
        self.event_rows = set()
        self.summary_rows = {}
        self.face_table_exists = True

    def transaction(self):
        return Transaction(self)

    def execute(self, query, params=None):
        self.calls.append((query, params, self.in_transaction))
        if "to_regclass('public.face_matches')" in query:
            return Cursor(("face_matches" if self.face_table_exists else None,))
        if "INSERT INTO tracking_frame_registry" in query:
            key = tuple(params[:3])
            if key in self.frame_registry:
                return Cursor()
            self.frame_registry[key] = params[4]
            return Cursor((params[4],))
        if "SELECT content_hash" in query:
            key = tuple(params)
            return Cursor((self.frame_registry[key],) if key in self.frame_registry else None)
        if "INSERT INTO event_id_registry" in query:
            self.event_registry.setdefault(params[0], params[1])
            return Cursor()
        if "SELECT event_time FROM event_id_registry" in query:
            return Cursor((self.event_registry[params[0]],))
        if "INSERT INTO occupancy" in query:
            return Cursor((params[0],))
        if "INSERT INTO summaries" in query:
            if params[0] in self.summary_rows:
                return Cursor()
            self.summary_rows[params[0]] = (
                params[0],
                params[1],
                params[2],
                params[3],
                params[4],
                params[5],
                params[6],
                params[7].obj,
                params[8].obj,
            )
            return Cursor((params[0],))
        if "FROM summaries WHERE summary_id" in query:
            row = self.summary_rows.get(params[0])
            return Cursor(
                (row[1], row[2], row[3], row[4], row[5], row[7], row[8])
                if row is not None
                else None
            )
        if "INSERT INTO events" in query:
            key = params[0], params[1]
            if key in self.event_rows:
                return Cursor()
            self.event_rows.add(key)
            return Cursor((params[0],))
        if "WITH expired_alerts" in query or "WITH expired_events" in query:
            return Cursor((1, 1))
        if query.lstrip().startswith("SELECT count(*)"):
            return Cursor((2,))
        if query.lstrip().startswith("DELETE"):
            return Cursor(rowcount=3)
        return Cursor()


class FakeDatabase:
    def __init__(self):
        self.connection_value = RecordingConnection()
        self.activation_time = ACTIVATION

    @contextmanager
    def connection(self):
        yield self.connection_value


class StorageRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_postgres_tracking_frame_writes_all_records_in_one_idempotent_transaction(self):
        database = FakeDatabase()
        repository = PostgresTrackingFrameRepository(database)
        camera_id, session_id, zone_id = uuid4(), uuid4(), uuid4()
        captured_at = ACTIVATION + timedelta(seconds=3)
        event = EventEnvelope(
            event_id=uuid4(),
            event_type=EventType.PERSON_PRESENT,
            camera_id=camera_id,
            session_id=session_id,
            event_time=captured_at,
            created_at=captured_at,
            track_id=7,
        )
        frame = TrackingFrameWrite(
            camera_id=camera_id,
            session_id=session_id,
            source_frame_number=4,
            event_time=captured_at,
            tracks=(TrackRecord(TrackIdentity(camera_id, session_id, 7), captured_at, captured_at),),
            ended_track_ids=(),
            occupancy_snapshots=(
                OccupancySnapshot(
                    uuid4(), camera_id, session_id, zone_id, captured_at, captured_at, 1, 1, 0
                ),
            ),
            events=(event,),
        )

        await repository.persist_frame(frame)
        write_count = len(database.connection_value.calls)
        await repository.persist_frame(frame)

        connection = database.connection_value
        self.assertEqual(connection.transaction_count, 2)
        self.assertEqual(connection.transaction_outcomes, [True, True])
        self.assertTrue(all(call[2] for call in connection.calls))
        self.assertEqual(len(connection.calls), write_count + 2)
        self.assertTrue(any("INSERT INTO occupancy" in call[0] for call in connection.calls))
        self.assertTrue(any("INSERT INTO events" in call[0] for call in connection.calls))

        conflicting = TrackingFrameWrite(
            camera_id=camera_id,
            session_id=session_id,
            source_frame_number=4,
            event_time=captured_at,
            tracks=frame.tracks,
            ended_track_ids=(),
            occupancy_snapshots=(
                OccupancySnapshot(
                    uuid4(), camera_id, session_id, zone_id, captured_at, captured_at, 2, 1, 0
                ),
            ),
            events=(event,),
        )
        with self.assertRaisesRegex(TrackingFrameRepositoryError, "different tracking results"):
            await repository.persist_frame(conflicting)

    async def test_postgres_tracking_frame_rejects_pre_activation_writes_without_opening_database(self):
        database = FakeDatabase()
        repository = PostgresTrackingFrameRepository(database)
        camera_id, session_id = uuid4(), uuid4()
        before = ACTIVATION - timedelta(microseconds=1)
        frame = TrackingFrameWrite(camera_id, session_id, 1, before, (), (), (), ())

        with self.assertRaisesRegex(TrackingFrameRepositoryError, "activation time"):
            await repository.persist_frame(frame)
        self.assertEqual(database.connection_value.calls, [])

    async def test_postgres_retention_dry_run_and_deletion_use_activation_bounded_transactions(self):
        database = FakeDatabase()
        repository = PostgresRetentionRepository(database)
        cutoffs = RetentionCutoffs(
            ACTIVATION,
            ACTIVATION + timedelta(days=7),
            ACTIVATION + timedelta(days=7),
            ACTIVATION + timedelta(days=30),
            ACTIVATION + timedelta(days=365),
        )

        preview = await repository.apply_retention(cutoffs, dry_run=True)
        connection = database.connection_value
        self.assertTrue(preview.dry_run)
        self.assertEqual(preview.affected_rows["events"], 2)
        self.assertTrue(all(call[2] for call in connection.calls))
        self.assertFalse(any("DELETE " in call[0] for call in connection.calls))
        self.assertTrue(all(ACTIVATION in call[1] for call in connection.calls if call[1] is not None))

        connection.calls.clear()
        result = await repository.apply_retention(cutoffs, dry_run=False)
        self.assertFalse(result.dry_run)
        self.assertTrue(any("DELETE FROM events" in call[0] for call in connection.calls))
        self.assertTrue(any("DELETE FROM occupancy" in call[0] for call in connection.calls))
        self.assertEqual(connection.transaction_count, 2)
        self.assertEqual(connection.transaction_outcomes, [True, True])

    async def test_retention_skips_missing_face_table_with_warning(self):
        database = FakeDatabase()
        database.connection_value.face_table_exists = False
        repository = PostgresRetentionRepository(database)
        cutoffs = RetentionCutoffs(
            ACTIVATION, ACTIVATION + timedelta(days=7), ACTIVATION + timedelta(days=7),
            ACTIVATION + timedelta(days=30), ACTIVATION + timedelta(days=365),
        )
        with self.assertLogs("retention", level="WARNING") as logs:
            preview = await repository.apply_retention(cutoffs, dry_run=True)
            result = await repository.apply_retention(cutoffs, dry_run=False)
        self.assertEqual(preview.affected_rows["face_matches"], 0)
        self.assertEqual(result.affected_rows["face_matches"], 0)
        self.assertTrue(any("face_matches table is not installed" in item for item in logs.output))
        self.assertFalse(any("FROM face_matches" in call[0] for call in database.connection_value.calls))

    async def test_summary_record_rejects_empty_text_and_naive_windows(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            SummaryRecord(
                uuid4(),
                None,
                "daily",
                ACTIVATION,
                ACTIVATION + timedelta(days=1),
                " ",
                ACTIVATION + timedelta(days=1),
            )
        with self.assertRaisesRegex(ValueError, "timezone"):
            SummaryRecord(
                uuid4(),
                None,
                "daily",
                datetime(2026, 11, 28),
                datetime(2026, 11, 29, tzinfo=UTC),
                "Summary",
                ACTIVATION,
            )

    async def test_summary_and_generated_event_commit_in_one_transaction(self):
        from repositories.postgres_summaries import PostgresSummaryRepository

        database = FakeDatabase()
        repository = PostgresSummaryRepository(database)
        summary_id = uuid4()
        period_end = ACTIVATION + timedelta(hours=1)
        reference = {"type": "events", "id": str(uuid4()), "event_time": period_end.isoformat()}
        record = SummaryRecord(
            summary_id,
            None,
            "hourly",
            ACTIVATION,
            period_end,
            "One person entered.",
            period_end,
            facts={"event_counts": {"PERSON_ENTERED": 1}},
            source_references=(reference,),
        )
        generated = EventEnvelope(
            event_id=uuid4(),
            event_type=EventType.SUMMARY_GENERATED,
            camera_id=None,
            session_id=None,
            event_time=period_end,
            created_at=period_end,
            summary_id=str(summary_id),
            metadata={"source": "summary-test"},
        )

        inserted = await repository.persist_summary(record, (generated,))
        replayed = await repository.persist_summary(record, (generated,))

        connection = database.connection_value
        self.assertTrue(inserted)
        self.assertFalse(replayed)
        self.assertEqual(connection.transaction_count, 2)
        self.assertEqual(connection.transaction_outcomes, [True, True])
        self.assertTrue(all(call[2] for call in connection.calls))
        self.assertEqual(len(connection.summary_rows), 1)
        self.assertTrue(any("INSERT INTO events" in call[0] for call in connection.calls))

    async def test_summary_repository_rejects_pre_activation_sources(self):
        from repositories.postgres_summaries import PostgresSummaryRepository, SummaryRepositoryError

        database = FakeDatabase()
        repository = PostgresSummaryRepository(database)
        record = SummaryRecord(
            uuid4(),
            None,
            "hourly",
            ACTIVATION,
            ACTIVATION + timedelta(hours=1),
            "Summary.",
            ACTIVATION + timedelta(hours=1),
            source_references=(
                {"type": "events", "id": str(uuid4()), "event_time": (ACTIVATION - timedelta(seconds=1)).isoformat()},
            ),
        )

        with self.assertRaisesRegex(SummaryRepositoryError, "before the configured activation"):
            await repository.persist_summary(record)
        self.assertEqual(database.connection_value.calls, [])


if __name__ == "__main__":
    unittest.main()
