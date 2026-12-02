import json
import tempfile
import unittest
from pathlib import Path

from services.tracking.config import (
    TrackingConfigError,
    load_camera_tracking_configs,
    select_camera_tracking_config,
)
from services.tracking.models import CrossingDirection, CrossingKind


CAMERA_CONFIG = {
    "camera_1": {
        "entry_lines": [
            {"name": "main_gate", "direction": "in_to_out", "points": [10, 20, 90, 20]},
        ],
        "exit_lines": [
            {"name": "main_gate_exit", "direction": "out_to_in", "points": [10, 40, 90, 40]},
        ],
        "zones": [
            {
                "name": "restricted_area",
                "type": "polygon",
                "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "crowd_threshold": 3,
                "loitering_seconds": 30,
                "restricted": True,
            },
        ],
    },
}


class CameraTrackingConfigTests(unittest.TestCase):
    def write_config(self, value: str | dict) -> Path:
        temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False)
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        if isinstance(value, str):
            temporary.write(value)
        else:
            json.dump(value, temporary)
        temporary.close()
        return Path(temporary.name)

    def test_loads_stable_camera_ids_line_semantics_and_frame_normalization(self):
        config = load_camera_tracking_configs(self.write_config(CAMERA_CONFIG))["camera_1"]
        second_load = load_camera_tracking_configs(self.write_config(CAMERA_CONFIG))["camera_1"]
        zones, lines = config.geometry(100, 100)

        self.assertEqual(config.camera_id, second_load.camera_id)
        self.assertEqual(zones[0].polygon, ((0, 0), (1, 0), (1, 1), (0, 1)))
        self.assertEqual(zones[0].crowd_threshold, 3)
        self.assertEqual(zones[0].loitering_seconds, 30)
        self.assertTrue(zones[0].restricted)
        self.assertEqual(lines[0].event_kind, CrossingKind.ENTERED)
        self.assertEqual(lines[0].enter_direction, CrossingDirection.NEGATIVE_TO_POSITIVE)
        self.assertEqual(lines[0].zone_id, zones[0].zone_id)
        self.assertEqual(lines[1].event_kind, CrossingKind.EXITED)
        self.assertEqual(lines[1].enter_direction, CrossingDirection.POSITIVE_TO_NEGATIVE)

    def test_rejects_bad_json_keys_geometry_and_ambiguous_overlaps(self):
        with self.subTest("duplicate key"), self.assertRaisesRegex(TrackingConfigError, "Duplicate JSON key"):
            load_camera_tracking_configs(self.write_config('{"cam":{"zones":[]},"cam":{"zones":[]}}'))

        invalid_polygon = json.loads(json.dumps(CAMERA_CONFIG))
        invalid_polygon["camera_1"]["zones"][0]["points"] = [[0, 0], [100, 100], [0, 100], [80, 0]]
        with self.subTest("self intersecting polygon"), self.assertRaisesRegex(TrackingConfigError, "self-intersect"):
            load_camera_tracking_configs(self.write_config(invalid_polygon))

        overlapping_lines = json.loads(json.dumps(CAMERA_CONFIG))
        overlapping_lines["camera_1"]["exit_lines"][0]["points"] = [10, 20, 90, 20]
        with self.subTest("overlapping lines"), self.assertRaisesRegex(TrackingConfigError, "overlapping line"):
            load_camera_tracking_configs(self.write_config(overlapping_lines))

        overlapping_zones = json.loads(json.dumps(CAMERA_CONFIG))
        overlapping_zones["camera_1"]["zones"].append(
            {
                "name": "overlap",
                "type": "polygon",
                "points": [[50, 50], [100, 50], [100, 100], [50, 100]],
            }
        )
        with self.subTest("overlapping zones"), self.assertRaisesRegex(TrackingConfigError, "overlapping zone"):
            load_camera_tracking_configs(self.write_config(overlapping_zones))

    def test_rejects_unknown_camera_and_out_of_frame_geometry(self):
        configs = load_camera_tracking_configs(self.write_config(CAMERA_CONFIG))
        with self.assertRaisesRegex(TrackingConfigError, "CAMMATE_CAMERA_ID"):
            select_camera_tracking_config({**configs, "camera_2": configs["camera_1"]}, None)
        with self.assertRaisesRegex(TrackingConfigError, "not present"):
            select_camera_tracking_config(configs, "unknown")
        with self.assertRaisesRegex(TrackingConfigError, "outside the active"):
            configs["camera_1"].geometry(50, 50)

    def test_postgres_camera_key_must_be_a_registered_uuid(self):
        configs = load_camera_tracking_configs(self.write_config(CAMERA_CONFIG))
        with self.assertRaisesRegex(TrackingConfigError, "registered UUID"):
            select_camera_tracking_config(configs, None, require_uuid_key=True)


if __name__ == "__main__":
    unittest.main()
