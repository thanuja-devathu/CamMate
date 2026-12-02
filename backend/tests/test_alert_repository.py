import unittest
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import psycopg

from repositories.interfaces import AlertQuery
from repositories.postgres_alerts import AlertRepositoryError, PostgresAlertRepository
from app.events import EventEnvelope, EventType
from services.history.models import AlertRecord


UTC = timezone.utc
ACTIVATION = datetime(2026, 11, 28, tzinfo=UTC)


class Cursor:
    def __init__(self, row=None, rows=None):
        self.row = row
        self.rows = rows or []

    def fetchone(self):
        return self.row

    def fetchall(self):
        return self.rows


class Connection:
    def __init__(self):
        self.calls = []
        self.registry = {}
        self.alerts = {}
        self.query_rows = []
        self.failure = None

    def transaction(self):
        return nullcontext(self)

    def execute(self, query, params=None):
        self.calls.append((query, params))
        if self.failure:
            raise self.failure
        if "INSERT INTO alert_id_registry" in query:
            self.registry.setdefault(params[0], params[1])
            return Cursor()
        if "SELECT event_time FROM alert_id_registry" in query:
            event_time = self.registry.get(params[0])
            return Cursor((event_time,) if event_time is not None else None)
        if "INSERT INTO alerts" in query:
            key = params[0], params[1]
            if key in self.alerts:
                return Cursor()
            self.alerts[key] = (
                params[2],
                params[3],
                params[4],
                params[5],
                params[6],
                params[7],
                params[8],
                params[9].obj,
            )
            return Cursor((params[0],))
        if "SELECT created_at, resolved_at" in query:
            return Cursor(self.alerts.get((params[0], params[1])))
        if "UPDATE alerts SET status = 'acknowledged'" in query:
            key = params[0], params[1]
            if key not in self.alerts or self.alerts[key][5] != "open":
                return Cursor()
            values = list(self.alerts[key])
            values[5] = "acknowledged"
            self.alerts[key] = tuple(values)
            return Cursor((params[0],))
        if "UPDATE alerts" in query:
            key = params[1], params[2]
            if key not in self.alerts or self.alerts[key][5] == "resolved":
                return Cursor()
            values = list(self.alerts[key])
            values[1] = params[0]
            values[5] = "resolved"
            self.alerts[key] = tuple(values)
            return Cursor((params[1],))
        if "FROM alerts AS a" in query:
            return Cursor(rows=self.query_rows)
        return Cursor()


class Database:
    def __init__(self):
        self.connection_value = Connection()
        self.activation_time = ACTIVATION

    @contextmanager
    def connection(self):
        yield self.connection_value


def alert(**changes):
    base = {
        "alert_id": uuid4(),
        "event_time": ACTIVATION + timedelta(seconds=1),
        "created_at": ACTIVATION + timedelta(seconds=2),
        "resolved_at": None,
        "rule_id": uuid4(),
        "event_id": uuid4(),
        "event_event_time": ACTIVATION + timedelta(seconds=1),
        "status": "open",
        "severity": "high",
        "metadata": {"source": "test"},
    }
    base.update(changes)
    return AlertRecord(**base)


class AlertRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_weapon_event_and_alert_use_same_transaction(self):
        database = Database()
        repository = PostgresAlertRepository(database)
        record = alert()
        event = EventEnvelope(
            event_id=record.event_id, event_type=EventType.WEAPON_DETECTED,
            camera_id=uuid4(), session_id=uuid4(),
            event_time=record.event_event_time,
        )
        with patch("repositories.postgres_alerts.PostgresEventRepository.persist_on_connection") as persist:
            await repository.persist_weapon_event(event, record)
        persist.assert_called_once_with(database.connection_value, event)
        self.assertIn((record.alert_id, record.event_time), database.connection_value.alerts)
        with self.assertRaisesRegex(AlertRepositoryError, "reference"):
            await repository.persist_weapon_event(event, alert())

    async def test_persistence_is_idempotent_and_queries_are_activation_bounded(self):
        database = Database()
        repository = PostgresAlertRepository(database)
        record = alert()

        await repository.persist_alert(record)
        await repository.persist_alert(record)

        self.assertIn(record.alert_id, database.connection_value.registry)
        self.assertIn("ON CONFLICT (alert_id, event_time) DO NOTHING", database.connection_value.calls[3][0])
        self.assertEqual(len(database.connection_value.alerts), 1)

        database.connection_value.query_rows = [
            (
                record.alert_id,
                record.event_time,
                record.created_at,
                record.resolved_at,
                record.rule_id,
                record.event_id,
                record.event_event_time,
                record.status,
                record.severity,
                record.metadata,
                uuid4(),
                uuid4(), "THREAT_DETECTED", "Description", "/api/snapshots/test.jpg",
                {"_storage_v1": {"metadata": {"verification": "confirmed"}}},
            )
        ]
        results = await repository.query_alerts(
            AlertQuery(start_time=ACTIVATION - timedelta(days=1), status="open")
        )
        query, params = database.connection_value.calls[-1]
        self.assertIn("a.event_time >= %s", query)
        self.assertIn("a.event_event_time >= %s", query)
        self.assertIn("e.event_time >= %s", query)
        self.assertEqual(params[0:3], [ACTIVATION, ACTIVATION, ACTIVATION])
        self.assertEqual(params[3], "open")
        self.assertEqual(results[0].to_api()["event_time"], record.event_time.isoformat().replace("+00:00", "Z"))
        self.assertEqual(results[0].event_verification, "confirmed")

    async def test_pre_activation_alert_and_database_failures_are_reported(self):
        database = Database()
        repository = PostgresAlertRepository(database)
        old_alert = alert(event_time=ACTIVATION - timedelta(microseconds=1))
        with self.assertRaisesRegex(AlertRepositoryError, "activation time"):
            await repository.persist_alert(old_alert)
        self.assertEqual(database.connection_value.calls, [])

        database.connection_value.failure = psycopg.OperationalError(
            "connection failed for postgresql://user:secret@localhost/cammate"
        )
        with self.assertRaises(AlertRepositoryError) as caught:
            await repository.query_alerts(AlertQuery())
        self.assertNotIn("secret", str(caught.exception))

    async def test_resolution_is_scoped_to_registered_alert_and_time(self):
        database = Database()
        repository = PostgresAlertRepository(database)
        record = alert()
        await repository.persist_alert(record)

        resolved_at = ACTIVATION + timedelta(seconds=10)
        self.assertTrue(await repository.resolve_alert(record.alert_id, resolved_at))
        self.assertFalse(await repository.resolve_alert(uuid4(), resolved_at))
        self.assertEqual(database.connection_value.alerts[(record.alert_id, record.event_time)][5], "resolved")

    async def test_acknowledgment_and_resolution_do_not_break_event_replay(self):
        database = Database()
        repository = PostgresAlertRepository(database)
        record = alert()
        await repository.persist_alert(record)
        self.assertTrue(await repository.acknowledge_alert(record.alert_id))
        self.assertFalse(await repository.acknowledge_alert(record.alert_id))
        await repository.persist_alert(record)
        self.assertTrue(await repository.resolve_alert(record.alert_id, ACTIVATION + timedelta(seconds=10)))
        await repository.persist_alert(record)


if __name__ == "__main__":
    unittest.main()
