"""CamMate's one PostgreSQL database: provisioning, schema migration and exclusive ownership."""

from pathlib import Path

from app.config import Settings
from app.postgres_monitoring import PostgresMonitoringStore
from core.database import PostgresDatabase, PostgresError
from core.migrations import MigrationError, MigrationRunner
from core.monitoring_lease import MonitoringLeaseError
from core.owned_database import OwnedDatabaseError, provision

IDENTITY_FILE = ".cammate-database.json"

STORAGE_ERRORS = (OwnedDatabaseError, PostgresError, MigrationError, MonitoringLeaseError)


def identity_path(settings: Settings) -> Path:
    return settings.data_dir / IDENTITY_FILE


def prepare(settings: Settings, database: PostgresDatabase) -> tuple[str, ...]:
    """Create or reopen this installation's database, open the pool and apply pending migrations.

    Safe to repeat. It never touches a database CamMate did not create. Returns the migrations applied now.
    """
    if settings.postgres_admin_dsn is None:
        raise OwnedDatabaseError(
            "CAMMATE_POSTGRES_ADMIN_DSN is required: set it in .env to a PostgreSQL URL whose role may create databases."
        )
    database.use(provision(settings.postgres_admin_dsn.get_secret_value(), identity_path(settings)))
    database.open()
    try:
        return MigrationRunner(database).run()
    except Exception:
        database.close()
        raise


def take_ownership(database: PostgresDatabase, store: PostgresMonitoringStore) -> None:
    """Become the only active instance, then requeue work an earlier instance left in flight."""
    database.acquire_monitoring_lease()
    store.recover_interrupted()
