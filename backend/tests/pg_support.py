"""A disposable, ownership-verified PostgreSQL database shared by tests that need the monitoring store.

Opt in with CAMMATE_TEST_ADMIN_DSN (a PostgreSQL URL whose role may create databases). The database is created with a
random name, migrated once per test process and dropped at exit; no other database is touched.
"""
import atexit
import os
import shutil
import tempfile
import time
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from app import db
from app.config import Settings
from app.postgres_monitoring import PostgresMonitoringStore
from core.database import PostgresDatabase
from core.migrations import MigrationRunner
from core.owned_database import OwnedDatabaseError, provision, remove

ADMIN_DSN = os.environ.get("CAMMATE_TEST_ADMIN_DSN")
requires_postgres = unittest.skipUnless(ADMIN_DSN, "set CAMMATE_TEST_ADMIN_DSN to run PostgreSQL-backed tests")

_IDENTITY_TABLES = ("monitoring.rules", "monitoring.events", "monitoring.frame_analysis_jobs")
_TABLES = (
    "monitoring.frame_components", "monitoring.frame_batches", "monitoring.frame_analysis_jobs",
    "monitoring.frame_rule_states", "monitoring.frame_context_summaries", "monitoring.events",
    "monitoring.rules", "monitoring.telegram_links", "monitoring.ntfy_links",
)


class SharedDatabase:
    def __init__(self) -> None:
        assert ADMIN_DSN
        self.folder = Path(tempfile.mkdtemp(prefix="cammate-test-db-"))
        self.record = self.folder / "database.json"
        target = provision(ADMIN_DSN, self.record)
        with patch.dict(os.environ, {}, clear=True):
            self.settings = Settings(_env_file=None, postgres_admin_dsn=target,
                                     v2_activation_time=datetime.now(timezone.utc))
        self.database = PostgresDatabase(self.settings)
        try:
            self.database.open()
            MigrationRunner(self.database).run()
        except Exception:
            self.close()
            raise
        self.store = PostgresMonitoringStore(self.database)
        atexit.register(self.close)

    def close(self) -> None:
        self.database.close()
        for attempt in range(10):  # server-side sessions can take a moment to disappear after the pool closes
            try:
                remove(ADMIN_DSN, self.record)
                break
            except OwnedDatabaseError:
                if attempt == 9:
                    raise
                time.sleep(0.5)
        shutil.rmtree(self.folder, ignore_errors=True)

    def query(self, statement: str, params: tuple = ()) -> list[tuple]:
        with self.database.connection() as connection:
            return connection.execute(statement, params).fetchall()

    def execute(self, statement: str, params: tuple = ()) -> None:
        with self.database.connection() as connection:
            connection.execute(statement, params)

    @contextmanager
    def owned_store(self):
        """A second connection pool that holds the monitoring lease, as a freshly started instance would."""
        database = PostgresDatabase(self.settings)
        database.open()
        try:
            database.acquire_monitoring_lease()
            yield PostgresMonitoringStore(database)
        finally:
            database.close()

    def reset(self) -> None:
        # DELETE plus sequence reset: far faster than TRUNCATE on a durable server.
        with self.database.connection() as connection:
            for table in _TABLES:
                connection.execute(f"DELETE FROM {table}")
            for table in _IDENTITY_TABLES:
                connection.execute("SELECT setval(pg_get_serial_sequence(%s, 'id'), 1, false)", (table,))


_shared: SharedDatabase | None = None


def shared() -> SharedDatabase:
    global _shared
    if _shared is None:
        _shared = SharedDatabase()
    return _shared


class PostgresFixture:
    """Mixin: each test starts with an empty monitoring store installed as `app.db`'s backend."""

    shared: SharedDatabase

    def setUp(self) -> None:
        super().setUp()  # type: ignore[misc]
        self.shared = shared()
        self.shared.reset()
        db.configure(self.shared.store)
        self.addCleanup(db.configure, None)  # type: ignore[attr-defined]


class PostgresTestCase(PostgresFixture, unittest.TestCase):
    pass


class PostgresAsyncTestCase(PostgresFixture, unittest.IsolatedAsyncioTestCase):
    pass
