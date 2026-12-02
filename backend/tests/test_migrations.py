import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path

from core.migrations import MigrationError, MigrationRunner


class FakeCursor:
    def __init__(self, row=None):
        self._row = row

    def fetchone(self):
        return self._row


class FakeConnection:
    def __init__(self):
        self.applied = {}
        self.sql = []

    def transaction(self):
        return nullcontext(self)

    def execute(self, query, params=None, prepare=None):
        if query.startswith("SELECT checksum FROM schema_migrations"):
            checksum = self.applied.get(params[0])
            return FakeCursor((checksum,) if checksum else None)
        if query.startswith("CREATE TABLE IF NOT EXISTS schema_migrations") or query.startswith("SELECT pg_advisory"):
            return FakeCursor()
        if query.startswith("INSERT INTO schema_migrations"):
            self.applied[params[0]] = params[1]
            return FakeCursor()
        if "v2_fixture" in query:
            self.sql.append((query, prepare))
        return FakeCursor()


class FakeDatabase:
    def __init__(self):
        self.connection_value = FakeConnection()

    @contextmanager
    def connection(self):
        yield self.connection_value


class MigrationRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.file = self.directory / "0001_core.sql"
        self.file.write_text("CREATE TABLE v2_fixture (id UUID PRIMARY KEY);", encoding="utf-8")
        self.database = FakeDatabase()
        self.runner = MigrationRunner(self.database, self.directory)

    def test_runs_migration_once_and_tracks_checksum(self):
        self.assertEqual(self.runner.run(), ("0001",))
        self.assertEqual(self.runner.run(), ())
        self.assertEqual(len(self.database.connection_value.sql), 1)
        self.assertEqual(self.database.connection_value.sql[0][1], False)

    def test_refuses_to_change_an_applied_migration(self):
        self.runner.run()
        self.file.write_text("DROP TABLE v2_fixture;", encoding="utf-8")

        with self.assertRaisesRegex(MigrationError, "has changed"):
            self.runner.run()

    def test_rejects_malformed_or_missing_migration_sets(self):
        self.file.rename(self.directory / "migration.sql")
        with self.assertRaisesRegex(MigrationError, "Invalid migration filename"):
            self.runner.run()

        (self.directory / "migration.sql").unlink()
        with self.assertRaisesRegex(MigrationError, "No SQL migrations"):
            self.runner.run()


if __name__ == "__main__":
    unittest.main()
