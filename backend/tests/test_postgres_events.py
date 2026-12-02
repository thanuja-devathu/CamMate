import unittest
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import psycopg

from app.events import EventEnvelope, EventType
from repositories.interfaces import EventQuery
from repositories.postgres_events import EventRepositoryError, PostgresEventRepository


class Cursor:
    def __init__(self, row=None, rows=None):
        self._row = row
        self._rows = rows or []

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._rows


class FakeConnection:
    def __init__(self):
        self.registry = {}
        self.events = {}
        self.query = ""
        self.params = None
        self.fail_with = None

    def transaction(self):
        return nullcontext(self)

    def execute(self, query, params=None):
        self.query = query
        self.params = params
        if self.fail_with:
            raise self.fail_with
        if "ensure_month_partition" in query:
            return Cursor()
        if "INSERT INTO event_id_registry" in query:
            self.registry.setdefault(params[0], params[1])
            return Cursor()
        if "SELECT event_time FROM event_id_registry" in query:
            value = self.registry.get(params[0])
            return Cursor((value,) if value is not None else None)
        if "INSERT INTO events" in query:
            event_id, event_time, created_at, camera_id, session_id, event_type, confidence, description, snapshot, metadata, is_legacy = params
            key = (event_id, event_time)
            if key in self.events:
                return Cursor()
            stored_metadata = metadata.obj
            self.events[key] = (
                event_id, event_time, created_at, camera_id, session_id, event_type,
                confidence, snapshot, stored_metadata,
            )
            self.events[key + ("flags",)] = (
                camera_id, session_id, event_type, confidence, description, snapshot, stored_metadata, is_legacy,
            )
            return Cursor((event_id,))
        if "SELECT camera_id, session_id, event_type" in query:
            return Cursor(self.events.get((params[0], params[1], "flags")))
        if "SELECT event_time FROM event_id_registry" in query:
            value = self.registry.get(params[0])
            return Cursor((value,) if value is not None else None)
        if "FROM events WHERE event_id" in query:
            return Cursor(self.events.get((params[0], params[1])))
        if "COUNT(*)" in query:
            return Cursor(rows=[(EventType.PERSON_ENTERED.value, 3)])
        if query.lstrip().startswith("SELECT"):
            return Cursor(rows=[row for key, row in self.events.items() if len(key) == 2])
        raise AssertionError(f"Unexpected query: {query}")


class FakeDatabase:
    def __init__(self):
        self.connection_value = FakeConnection()
        self.activation_time = datetime(1970, 1, 1, tzinfo=timezone.utc)

    @contextmanager
    def connection(self):
        yield self.connection_value


def new_event(**changes):
    values = {
        "event_id": uuid4(),
        "event_type": EventType.SCENE_SUMMARIZED,
        "camera_id": uuid4(),
        "session_id": uuid4(),
        "event_time": datetime.now(timezone.utc),
        "created_at": datetime.now(timezone.utc),
        "summary": "A person is entering.",
        "metadata": {"source": "test"},
    }
    values.update(changes)
    return EventEnvelope(**values)


class PostgresEventRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_persist_is_idempotent_and_get_restores_event_payload(self):
        database = FakeDatabase()
        repository = PostgresEventRepository(database)
        event = new_event()

        await repository.persist(event)
        await repository.persist(event)
        restored = await repository.get(event.event_id)

        self.assertEqual(restored.event_id, event.event_id)
        self.assertEqual(restored.event_time, event.event_time)
        self.assertEqual(restored.created_at, event.created_at)
        self.assertEqual(restored.summary, event.summary)
        self.assertEqual(restored.metadata, event.metadata)
        self.assertEqual(len(database.connection_value.registry), 1)

    async def test_same_event_id_with_different_timestamp_or_payload_is_rejected(self):
        database = FakeDatabase()
        repository = PostgresEventRepository(database)
        event = new_event()
        await repository.persist(event)

        with self.assertRaisesRegex(EventRepositoryError, "different event_time"):
            await repository.persist(new_event(event_id=event.event_id, event_time=event.event_time + timedelta(seconds=1)))
        with self.assertRaisesRegex(EventRepositoryError, "different event data"):
            await repository.persist(new_event(
                event_id=event.event_id,
                event_time=event.event_time,
                created_at=event.created_at,
                summary="Different event",
                metadata=event.metadata,
                camera_id=event.camera_id,
                session_id=event.session_id,
            ))

    async def test_database_errors_are_reported_without_connection_details(self):
        database = FakeDatabase()
        database.connection_value.fail_with = psycopg.OperationalError(
            "connection failed for postgresql://user:password@localhost/cammate"
        )
        repository = PostgresEventRepository(database)

        with self.assertRaises(EventRepositoryError) as caught:
            await repository.query(EventQuery())

        self.assertNotIn("password", str(caught.exception))

    async def test_query_filters_are_parameterized_and_order_is_stable(self):
        database = FakeDatabase()
        repository = PostgresEventRepository(database)
        camera_id = uuid4()
        start = datetime(2026, 11, 1, tzinfo=timezone.utc)
        end = datetime(2026, 11, 2, tzinfo=timezone.utc)
        query = EventQuery(
            camera_id=camera_id,
            event_type=EventType.PERSON_ENTERED,
            start_time=start,
            end_time=end,
            limit=20,
            offset=40,
        )

        await repository.query(query)

        connection = database.connection_value
        self.assertIn("camera_id = %s", connection.query)
        self.assertIn("event_time >= %s", connection.query)
        self.assertIn("event_time <= %s", connection.query)
        self.assertIn("ORDER BY event_time DESC, event_id ASC", connection.query)
        self.assertEqual(
            connection.params,
            [
                database.activation_time,
                camera_id,
                EventType.PERSON_ENTERED.value,
                start,
                end,
                20,
                40,
            ],
        )

    async def test_activation_boundary_blocks_old_events_and_hides_old_history(self):
        database = FakeDatabase()
        database.activation_time = datetime(2026, 11, 28, tzinfo=timezone.utc)
        repository = PostgresEventRepository(database)
        old_event = new_event(event_time=datetime(2026, 11, 27, tzinfo=timezone.utc))

        with self.assertRaisesRegex(EventRepositoryError, "before the configured activation"):
            await repository.persist(old_event)

        database.connection_value.registry[old_event.event_id] = old_event.event_time
        self.assertIsNone(await repository.get(old_event.event_id))

        await repository.query(EventQuery())
        self.assertIn("event_time >= %s", database.connection_value.query)
        self.assertEqual(database.connection_value.params[0], database.activation_time)

    async def test_event_aggregations_are_exact_parameterized_and_activation_bounded(self):
        database = FakeDatabase()
        database.activation_time = datetime(2026, 11, 28, tzinfo=timezone.utc)
        repository = PostgresEventRepository(database)
        counts = await repository.count_by_type(
            (EventType.PERSON_ENTERED, EventType.PERSON_EXITED),
            database.activation_time - timedelta(days=1),
            database.activation_time + timedelta(days=1),
        )

        self.assertEqual(counts, {EventType.PERSON_ENTERED: 3})
        query, params = database.connection_value.query, database.connection_value.params
        self.assertIn("COUNT(*)", query)
        self.assertIn("event_type = ANY(%s)", query)
        self.assertEqual(params[0], database.activation_time)
        self.assertEqual(params[2], [EventType.PERSON_ENTERED.value, EventType.PERSON_EXITED.value])

    async def test_query_bounds_and_timestamps_are_validated(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            EventQuery(limit=101)
        with self.assertRaisesRegex(ValueError, "timezone"):
            EventQuery(start_time=datetime(2026, 11, 1))
        with self.assertRaisesRegex(ValueError, "start_time"):
            EventQuery(
                start_time=datetime(2026, 11, 2, tzinfo=timezone.utc),
                end_time=datetime(2026, 11, 1, tzinfo=timezone.utc),
            )


if __name__ == "__main__":
    unittest.main()
