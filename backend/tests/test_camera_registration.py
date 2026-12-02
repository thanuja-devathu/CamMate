import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from repositories.postgres_cameras import PostgresCameraSessionRepository
from repositories.postgres_tracking import PostgresZoneRepository
from services.tracking.config import load_camera_tracking_configs
from tests.pg_support import PostgresTestCase, requires_postgres


def camera_config(camera_id):
    return {
        str(camera_id): {
            "entry_lines": [{"name": "entry", "direction": "in_to_out", "points": [0, 20, 100, 20]}],
            "zones": [{"name": "lobby", "type": "polygon", "points": [[0, 20], [100, 20], [100, 80], [0, 80]]}],
        }
    }


@requires_postgres
class CameraRegistrationTests(PostgresTestCase, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self.camera_id = uuid4()
        self.addCleanup(self.remove_camera)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "zones.json"
        path.write_text(json.dumps(camera_config(self.camera_id)))
        self.camera = load_camera_tracking_configs(path)[str(self.camera_id)]
        self.zones, self.lines = self.camera.geometry(100, 100)
        self.registry = PostgresZoneRepository(self.shared.database)

    def remove_camera(self):
        for table in ("camera_sessions", "crossing_lines", "zones", "cameras"):
            self.shared.execute(f"DELETE FROM {table} WHERE camera_id = %s", (self.camera_id,))

    def counts(self):
        return tuple(
            self.shared.query(f"SELECT count(*) FROM {table} WHERE camera_id = %s", (self.camera_id,))[0][0]
            for table in ("cameras", "zones", "crossing_lines")
        )

    async def test_session_cannot_start_for_an_unregistered_camera(self):
        sessions = PostgresCameraSessionRepository(self.shared.database)
        with self.assertRaises(Exception) as caught:
            await sessions.start_session(self.camera_id, uuid4(), datetime.now(timezone.utc))
        self.assertIn("camera-session write failed", str(caught.exception))

    async def test_registration_creates_everything_a_session_needs_and_is_repeatable(self):
        for _ in range(2):
            await self.registry.register_camera(self.camera_id, self.camera.key, self.zones, self.lines)
        self.assertEqual(self.counts(), (1, len(self.zones), len(self.lines)))
        sessions = PostgresCameraSessionRepository(self.shared.database)
        await sessions.start_session(self.camera_id, uuid4(), datetime.now(timezone.utc))

    async def test_saved_configuration_reads_back_unchanged(self):
        await self.registry.register_camera(self.camera_id, self.camera.key, self.zones, self.lines)
        zones, lines = await self.registry.list_configuration(self.camera_id)
        self.assertEqual({zone.zone_id for zone in zones}, {zone.zone_id for zone in self.zones})
        self.assertEqual(
            {(line.line_id, line.event_kind, line.enter_direction) for line in lines},
            {(line.line_id, line.event_kind, line.enter_direction) for line in self.lines},
        )
        self.assertTrue(all(line.event_kind is not None for line in lines))

    async def test_registration_updates_changed_geometry_without_duplicating(self):
        await self.registry.register_camera(self.camera_id, self.camera.key, self.zones, self.lines)
        before = self.shared.query("SELECT polygon_json FROM zones WHERE camera_id = %s", (self.camera_id,))
        _, wide_lines = self.camera.geometry(200, 100)
        wide_zones, _ = self.camera.geometry(200, 100)
        await self.registry.register_camera(self.camera_id, self.camera.key, wide_zones, wide_lines)
        after = self.shared.query("SELECT polygon_json FROM zones WHERE camera_id = %s", (self.camera_id,))
        self.assertNotEqual(before, after)
        self.assertEqual(self.counts(), (1, len(self.zones), len(self.lines)))


if __name__ == "__main__":
    unittest.main()
