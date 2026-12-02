"""PostgreSQL connection pool for CamMate's dedicated database."""

import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator
from uuid import NAMESPACE_URL, uuid5

import psycopg
from psycopg import Connection
from psycopg_pool import ConnectionPool, PoolTimeout

from app.config import Settings
from core.monitoring_lease import MonitoringLease, MonitoringLeaseError


class PostgresError(RuntimeError):
    """A PostgreSQL operation failed; messages deliberately omit connection details."""


class PostgresDatabase:
    """Pool over CamMate's own database. The URL comes from `use()` (provisioning) or the administration setting."""

    def __init__(self, settings: Settings, dsn: str | None = None):
        self.activation_time: datetime = settings.v2_activation_time
        self.deployment_id = uuid5(NAMESPACE_URL, f"cammate:{settings.data_dir.resolve()}")
        self._timeout = settings.v2_postgres_connect_timeout
        self._min_size = settings.v2_postgres_min_pool_size
        self._max_size = settings.v2_postgres_max_pool_size
        self._dsn = dsn or (settings.postgres_admin_dsn.get_secret_value() if settings.postgres_admin_dsn else None)
        self._pool: ConnectionPool | None = None
        self._opened = False
        self._lock = threading.Lock()
        self._monitoring_lease: MonitoringLease | None = None

    def use(self, dsn: str) -> None:
        """Select the database to connect to; only valid before the pool is opened."""
        with self._lock:
            if self._opened:
                raise PostgresError("The database cannot change while the connection pool is open.")
            self._dsn = dsn

    def acquire_monitoring_lease(self) -> None:
        with self._lock:
            if not self._opened:
                raise PostgresError("PostgreSQL connection pool is not open.")
            if self._monitoring_lease is not None:
                raise PostgresError("Monitoring ownership has already been acquired.")
            lease = MonitoringLease(self._dsn, self._timeout)
            lease.acquire()
            self._monitoring_lease = lease

    def open(self) -> None:
        with self._lock:
            if self._opened:
                return
            if not self._dsn:
                raise PostgresError("No PostgreSQL database is configured; set CAMMATE_POSTGRES_ADMIN_DSN.")
            pool = ConnectionPool(conninfo=self._dsn, min_size=self._min_size, max_size=self._max_size,
                                  timeout=self._timeout, open=False)
            try:
                pool.open(wait=True, timeout=self._timeout)
            except (psycopg.Error, PoolTimeout):
                pool.close()
                raise PostgresError(
                    "Cannot connect to PostgreSQL; verify CAMMATE_POSTGRES_ADMIN_DSN and database availability."
                ) from None
            self._pool = pool
            self._opened = True
        try:
            self.check()
        except PostgresError:
            self.close()
            raise

    def check(self) -> None:
        if not self._opened:
            raise PostgresError("PostgreSQL connection pool is not open.")
        try:
            with self._pool.connection(timeout=self._timeout) as connection:  # type: ignore[union-attr]
                with connection.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    result = cursor.fetchone()
        except (psycopg.Error, PoolTimeout):
            raise PostgresError("PostgreSQL health check failed.") from None
        if result != (1,):
            raise PostgresError("PostgreSQL health check returned an unexpected result.")

    @contextmanager
    def connection(self, *, require_monitoring_lease: bool = False) -> Iterator[Connection]:
        if not self._opened:
            raise PostgresError("PostgreSQL connection pool is not open.")
        try:
            with self._pool.connection(timeout=self._timeout) as connection:  # type: ignore[union-attr]
                lease = self._monitoring_lease
                if require_monitoring_lease and lease is None:
                    raise MonitoringLeaseError("Monitoring ownership is required for recovery.")
                if lease is not None:
                    lease.guard(connection)
                yield connection
        except PoolTimeout:
            raise PostgresError("PostgreSQL connection pool is unavailable or exhausted.") from None

    def close(self) -> None:
        with self._lock:
            if self._opened and self._pool is not None:
                self._pool.close()
                self._pool = None
                self._opened = False
            if self._monitoring_lease is not None:
                self._monitoring_lease.close()
                self._monitoring_lease = None
