import unittest
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

from repositories.postgres_analysis_status import AnalysisStatusRepositoryError, PostgresAnalysisStatusRepository
from services.history.analysis_status import AnalysisStatus

ACTIVATION = datetime(2026, 11, 28, tzinfo=timezone.utc)


class _Cursor:
    def __init__(self, value):
        self.value = value

    def fetchone(self):
        return self.value


class _Connection:
    def __init__(self):
        self.result = (uuid4(),)
        self.calls = []

    def transaction(self):
        return nullcontext()

    def execute(self, query, params):
        self.calls.append((query, params))
        return _Cursor(self.result)


class _Database:
    activation_time = ACTIVATION

    def __init__(self):
        self.conn = _Connection()
        self.deployment_id = uuid4()

    @contextmanager
    def connection(self):
        yield self.conn


class AnalysisStatusTests(unittest.IsolatedAsyncioTestCase):
    def record(self, started=ACTIVATION):
        return AnalysisStatus.make(
            uuid4(), uuid4(), "weapon_analysis", "frame:1",
            status="PARTIAL_COVERAGE", started_at=started, completed_at=started,
            frames_attempted=1, frames_processed=1,
        )

    async def test_persistence_is_activation_bounded(self):
        database = _Database()
        repository = PostgresAnalysisStatusRepository(database)
        with self.assertRaisesRegex(AnalysisStatusRepositoryError, "activation"):
            await repository.persist(self.record(ACTIVATION - timedelta(seconds=1)))
        self.assertEqual(database.conn.calls, [])
        await repository.persist(self.record())
        self.assertIn("IS NOT DISTINCT FROM", database.conn.calls[0][0])

    async def test_conflicting_evidence_id_is_rejected(self):
        database = _Database()
        database.conn.result = None
        with self.assertRaisesRegex(AnalysisStatusRepositoryError, "conflicts"):
            await PostgresAnalysisStatusRepository(database).persist(self.record())

    def test_invalid_frame_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "frame counts"):
            AnalysisStatus.make(
                uuid4(), uuid4(), "tracking", "final", status="FAILED",
                started_at=ACTIVATION, completed_at=ACTIVATION,
                frames_attempted=1, frames_processed=2,
            )

    def test_summary_recovery_closes_only_dead_owners_and_correlates_run(self):
        database = _Database()
        repository = PostgresAnalysisStatusRepository(database)
        owner = repository.owner_metadata()
        camera, session, dead_run, live_run = uuid4(), uuid4(), uuid4(), uuid4()
        rows = [(camera, session, ACTIVATION, "model", None, {"owner": owner, "run_id": str(run)})
                for run in (dead_run, live_run)]

        class Rows:
            def fetchall(self):
                return rows

        def execute(query, params):
            return Rows()

        with patch.object(database.conn, "execute", side_effect=execute), \
                patch("repositories.postgres_cameras.owner_is_dead", side_effect=[True, False]), \
                patch.object(repository, "persist_on_connection") as persist:
            self.assertEqual(repository._recover_interrupted_summaries(), 1)
        record = persist.call_args.args[1]
        self.assertEqual(record.status, "INTERRUPTED")
        self.assertEqual(record.metadata["run_id"], str(dead_run))
        self.assertTrue(record.metadata["terminal"])
