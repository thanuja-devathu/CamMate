"""Exclusive coordinator ownership and transactional fencing for monitoring."""

from uuid import uuid4

import psycopg
from psycopg import Connection


class MonitoringLeaseError(RuntimeError):
    """Monitoring ownership could not be obtained or has been superseded."""


class MonitoringLease:
    _LOCK_KEY = 0x43414D4D415445

    def __init__(self, dsn: str, timeout: float):
        self._dsn = dsn
        self._timeout = timeout
        self.token = uuid4()
        self._connection: Connection | None = None

    def acquire(self) -> None:
        if self._connection is not None:
            raise MonitoringLeaseError("Monitoring ownership has already been acquired.")
        connection = None
        try:
            connection = psycopg.connect(self._dsn, autocommit=True, connect_timeout=max(1, int(self._timeout)))
            if not connection.execute("SELECT pg_try_advisory_lock(%s)", (self._LOCK_KEY,)).fetchone()[0]:
                raise MonitoringLeaseError("Another CamMate instance owns this monitoring database.")
            connection.execute("SELECT set_config('lock_timeout', %s, false)",
                               (f"{max(1, int(self._timeout * 1000))}ms",))
            connection.execute(
                "INSERT INTO monitoring.instance_lease (singleton, token) VALUES (TRUE, %s) "
                "ON CONFLICT (singleton) DO UPDATE SET token = EXCLUDED.token",
                (self.token,),
            )
        except MonitoringLeaseError:
            if connection is not None:
                connection.close()
            raise
        except psycopg.Error:
            if connection is not None:
                connection.close()
            raise MonitoringLeaseError("Cannot establish monitoring database ownership.") from None
        self._connection = connection

    def guard(self, connection: Connection) -> None:
        # The shared row lock fences every transaction against a new owner's token.
        row = connection.execute(
            "SELECT token FROM monitoring.instance_lease WHERE singleton = TRUE FOR SHARE"
        ).fetchone()
        if row is None or row[0] != self.token:
            raise MonitoringLeaseError("Monitoring database ownership was lost; restart the application.")

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
