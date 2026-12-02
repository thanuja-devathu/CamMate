"""Checksum-verified, explicitly invoked PostgreSQL migrations."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import psycopg

from core.database import PostgresDatabase


_MIGRATION_FILE = re.compile(r"^(?P<version>\d{4})_[a-z0-9_]+\.sql$")
_ADVISORY_LOCK_ID = 0x43414D4D41544532


class MigrationError(RuntimeError):
    """A migration is malformed or conflicts with the recorded schema history."""


@dataclass(frozen=True)
class Migration:
    version: str
    sql: str
    checksum: str


class MigrationRunner:
    def __init__(self, database: PostgresDatabase, migrations_dir: Path | None = None):
        self._database = database
        self._migrations_dir = migrations_dir or Path(__file__).resolve().parents[1] / "migrations"

    def _load(self) -> tuple[Migration, ...]:
        if not self._migrations_dir.is_dir():
            raise MigrationError(f"Migration directory does not exist: {self._migrations_dir}")
        migrations = []
        seen_versions: set[str] = set()
        for path in sorted(self._migrations_dir.glob("*.sql")):
            match = _MIGRATION_FILE.fullmatch(path.name)
            if match is None:
                raise MigrationError(f"Invalid migration filename: {path.name}")
            version = match.group("version")
            if version in seen_versions:
                raise MigrationError(f"Duplicate migration version: {version}")
            sql = path.read_text(encoding="utf-8")
            if not sql.strip():
                raise MigrationError(f"Migration is empty: {path.name}")
            migrations.append(
                Migration(
                    version=version,
                    sql=sql,
                    checksum=hashlib.sha256(sql.encode("utf-8")).hexdigest(),
                )
            )
            seen_versions.add(version)
        if not migrations:
            raise MigrationError(f"No SQL migrations found in {self._migrations_dir}")
        return tuple(migrations)

    def run(self) -> tuple[str, ...]:
        applied_now = []
        for migration in self._load():
            try:
                with self._database.connection() as connection:
                    with connection.transaction():
                        connection.execute("SELECT pg_advisory_xact_lock(%s)", (_ADVISORY_LOCK_ID,))
                        connection.execute(
                            """
                            CREATE TABLE IF NOT EXISTS schema_migrations (
                                version TEXT PRIMARY KEY,
                                checksum TEXT NOT NULL,
                                applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                            )
                            """
                        )
                        row = connection.execute(
                            "SELECT checksum FROM schema_migrations WHERE version = %s",
                            (migration.version,),
                        ).fetchone()
                        if row is not None:
                            if row[0] != migration.checksum:
                                raise MigrationError(
                                    f"Applied migration {migration.version} has changed; add a new migration instead."
                                )
                            continue
                        connection.execute(migration.sql, prepare=False)
                        connection.execute(
                            "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                            (migration.version, migration.checksum),
                        )
                        applied_now.append(migration.version)
            except psycopg.Error as error:
                message = error.diag.message_primary if error.diag else "database operation failed"
                raise MigrationError(
                    f"Migration {migration.version} failed (SQLSTATE {error.sqlstate}): {message}"
                ) from error
        return tuple(applied_now)
