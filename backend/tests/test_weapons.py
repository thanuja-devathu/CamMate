import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import numpy as np

from app.config import Settings
from app.events import EventType
from repositories.interfaces import RepositoryError
from services.weapons.service import WeaponDetection, WeaponDetectionError, WeaponService, load_detector
from services.weapons.runtime import LiveWeaponRunner
from services.weapons.semantic import SemanticResult, SemanticWeaponDetector, SemanticWeaponService


UTC = timezone.utc
ACTIVATION = datetime(2026, 11, 28, tzinfo=UTC)
FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


class WeaponWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.camera = uuid4()
        self.session = uuid4()
        self.detector = Mock(model_name="test-detector", model_version="test-version")
        self.repository = AsyncMock()
        self.events = AsyncMock()
        self.service = WeaponService(
            self.detector, self.repository, self.events, ACTIVATION, 0.5, 30, False
        )

    async def test_single_detector_sample_is_an_unverified_candidate_without_alert(self):
        self.detector.detect.return_value = [WeaponDetection("gun", 0.8, (1, 2, 20, 30))]
        timestamp = ACTIVATION + timedelta(minutes=1)
        event = await self.service.process_frame(self.camera, self.session, 1, FRAME, timestamp)

        self.assertEqual(event.event_type, EventType.WEAPON_DETECTED)
        self.assertEqual(event.camera_id, self.camera)
        self.assertEqual(event.session_id, self.session)
        self.assertEqual(event.model_extra["weapon_class"], "gun")
        self.assertEqual(event.metadata["verification"], "unverified")
        written, alert = self.repository.persist_weapon_event.await_args.args
        self.assertEqual(written, event)
        self.assertIsNone(alert)
        self.events.broadcast_committed.assert_awaited_once_with(event)
        self.assertIsNone(await self.service.process_frame(self.camera, self.session, 2, FRAME, timestamp))
        self.assertEqual(self.repository.persist_weapon_event.await_count, 1)

    async def test_no_detection_low_confidence_and_pre_activation_do_not_publish(self):
        self.detector.detect.return_value = [WeaponDetection("gun", 0.2, (1, 2, 20, 30))]
        self.assertIsNone(await self.service.process_frame(
            self.camera, self.session, 1, FRAME, ACTIVATION - timedelta(seconds=1)
        ))
        self.detector.detect.assert_not_called()
        self.assertIsNone(await self.service.process_frame(
            self.camera, self.session, 1, FRAME, ACTIVATION
        ))
        self.repository.persist_weapon_event.assert_not_awaited()

    async def test_failure_does_not_consume_frame_or_cooldown(self):
        self.detector.detect.return_value = [WeaponDetection("gun", 0.8, (1, 2, 20, 30))]
        self.repository.persist_weapon_event.side_effect = [RepositoryError("unavailable"), None]
        with self.assertRaises(RepositoryError):
            await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        event = await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        self.assertIsNone(event)
        self.assertEqual(self.repository.persist_weapon_event.await_count, 2)
        first = self.repository.persist_weapon_event.await_args_list[0].args
        second = self.repository.persist_weapon_event.await_args_list[1].args
        self.assertEqual(first, second)
        self.events.broadcast_committed.assert_awaited_once_with(first[0])

    async def test_invalid_detector_output_fails_explicitly(self):
        self.detector.detect.return_value = [WeaponDetection("gun", 0.9, (1, 2, 120, 30))]
        with self.assertRaises(WeaponDetectionError):
            await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        self.repository.persist_weapon_event.assert_not_awaited()

    async def test_alerts_are_separately_optional(self):
        self.detector.detect.return_value = [WeaponDetection("gun", 0.8, (1, 2, 20, 30))]
        service = WeaponService(self.detector, self.repository, self.events, ACTIVATION, 0.5, 0, False)
        await service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        self.assertIsNone(self.repository.persist_weapon_event.await_args.args[1])


class WeaponConfigurationTests(unittest.TestCase):
    def test_feature_is_disabled_and_model_is_missing_by_default(self):
        settings = Settings(_env_file=None)
        self.assertFalse(settings.v2_weapon_enabled)
        self.assertFalse(settings.v2_weapon_alerts_enabled)
        self.assertEqual(settings.v2_weapon_detector_factory, "")

    def test_invalid_factory_is_not_silently_accepted(self):
        with self.assertRaises(WeaponDetectionError):
            load_detector("not-a-factory")
        with patch("services.weapons.service.importlib.import_module") as importer:
            importer.return_value.factory = lambda: object()
            with self.assertRaises(WeaponDetectionError):
                load_detector("example:factory")

    def test_dedicated_detector_alerts_cannot_bypass_temporal_confirmation(self):
        with self.assertRaisesRegex(ValueError, "temporal confirmation"):
            WeaponService(Mock(), AsyncMock(), AsyncMock(), ACTIVATION, 0.5, 30, True)


class WeaponRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_runner_uses_only_frames_from_the_active_tracking_generation(self):
        camera, session = uuid4(), uuid4()
        source = Mock()
        source.status.return_value = {
            "active": True, "connected": True, "generation": 2, "connection_generation": 3,
        }
        tracker = Mock()
        tracker.status.return_value = {
            "state": "tracking", "session_id": str(session),
            "source_generation": 2, "connection_generation": 2,
        }
        detector = Mock()
        detector.tracking_observation.return_value = SimpleNamespace(
            source_generation=2, connection_generation=3, source_frame_number=4,
            frame=FRAME, captured_at=ACTIVATION,
        )
        service = AsyncMock()
        runner = LiveWeaponRunner(source, detector, tracker, service, camera, 1)
        await runner._poll()
        service.process_frame.assert_not_awaited()
        tracker.status.return_value["connection_generation"] = 3
        await runner._poll()
        service.process_frame.assert_awaited_once_with(camera, session, 4, FRAME, ACTIVATION)
        await runner._poll()
        self.assertEqual(service.process_frame.await_count, 1)


def semantic_result(**overrides):
    values = {
        "analysis_executed": True, "weapon_visible": True, "weapon_type": "handgun",
        "person_holding_weapon": True, "threatening_action_visible": False,
        "confidence": 0.9, "evidence": "visible handgun", "uncertainty": "none",
    }
    return SemanticResult.model_validate(values | overrides)


class SemanticWeaponTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.camera, self.session = uuid4(), uuid4()
        self.tempdir = TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.detector = Mock(model_name="qwen3-vl:8b", model_version="test-digest")
        self.repository, self.events = AsyncMock(), AsyncMock()
        self.service = SemanticWeaponService(
            self.detector, self.repository, self.events, ACTIVATION, 0.5, 30, True, 10,
            snapshot_dir=Path(self.tempdir.name),
        )

    async def test_candidate_then_confirmed_alert_requires_two_samples(self):
        self.detector.analyze.return_value = semantic_result()
        first = await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        second = await self.service.process_frame(
            self.camera, self.session, 2, FRAME, ACTIVATION + timedelta(seconds=1)
        )
        self.assertEqual(first.metadata["verification"], "unverified")
        self.assertIsNone(self.repository.persist_weapon_event.await_args_list[0].args[1])
        self.assertEqual(second.metadata["verification"], "confirmed")
        self.assertTrue((Path(self.tempdir.name) / f"{second.event_id}.jpg").is_file())
        self.assertTrue(second.snapshot_path.startswith("/api/snapshots/weapon/"))
        self.assertEqual(self.repository.persist_weapon_event.await_args_list[1].args[1].severity, "high")
        await self.service.process_frame(
            self.camera, self.session, 3, FRAME, ACTIVATION + timedelta(seconds=2)
        )
        self.assertEqual(self.repository.persist_weapon_event.await_count, 2)

    async def test_shared_scene_result_confirms_without_separate_detector_request(self):
        self.detector.analyze.side_effect = AssertionError("Duplicate VLM request")
        self.service.use_scene_model("monitoring-model", "monitoring-digest")
        first = await self.service.process_frame(
            self.camera, self.session, 1, FRAME, ACTIVATION, result=semantic_result())
        second = await self.service.process_frame(
            self.camera, self.session, 2, FRAME, ACTIVATION + timedelta(seconds=1),
            result=semantic_result())
        self.detector.analyze.assert_not_called()
        self.assertEqual(first.metadata["verification"], "unverified")
        self.assertEqual(second.metadata["verification"], "confirmed")
        self.assertEqual(second.model_extra["model_name"], "monitoring-model")
        self.assertEqual(second.model_extra["model_version"], "monitoring-digest")

    async def test_new_loop_session_cannot_confirm_previous_session_candidate(self):
        self.detector.analyze.return_value = semantic_result(threatening_action_visible=True)
        first = await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        await self.service.end_session(self.camera, self.session)
        second = await self.service.process_frame(
            self.camera, uuid4(), 1, FRAME, ACTIVATION + timedelta(seconds=1)
        )
        self.assertEqual(first.metadata["verification"], "unverified")
        self.assertEqual(second.metadata["verification"], "unverified")
        self.assertTrue(all(call.args[1] is None for call in self.repository.persist_weapon_event.await_args_list))

    async def test_restarted_service_does_not_confirm_a_previous_process_candidate(self):
        self.detector.analyze.return_value = semantic_result(threatening_action_visible=True)
        first = await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        restarted = SemanticWeaponService(
            self.detector, self.repository, self.events, ACTIVATION, 0.5, 30, True, 10,
            snapshot_dir=Path(self.tempdir.name),
        )
        second = await restarted.process_frame(
            self.camera, self.session, 2, FRAME, ACTIVATION + timedelta(seconds=1)
        )
        self.assertEqual(first.metadata["verification"], "unverified")
        self.assertEqual(second.metadata["verification"], "unverified")
        self.assertTrue(all(call.args[1] is None for call in self.repository.persist_weapon_event.await_args_list))

    async def test_uncertainty_or_negative_resets_confirmation(self):
        self.detector.analyze.side_effect = [
            semantic_result(), semantic_result(uncertainty="possibly a phone"),
            semantic_result(), semantic_result(weapon_visible=False, weapon_type="unknown",
                                                person_holding_weapon=False, uncertainty="none"),
        ]
        for number in range(1, 5):
            await self.service.process_frame(
                self.camera, self.session, number, FRAME, ACTIVATION + timedelta(seconds=number)
            )
        self.assertEqual(self.repository.persist_weapon_event.await_count, 1)
        self.assertIsNone(self.repository.persist_weapon_event.await_args.args[1])
        self.assertEqual(self.service.status()["analysis_status"], "weapon_absent")

    async def test_candidate_cooldown_does_not_block_new_confirmation_after_uncertainty(self):
        self.detector.analyze.side_effect = [
            semantic_result(), semantic_result(uncertainty="possibly a phone"),
            semantic_result(threatening_action_visible=True),
            semantic_result(threatening_action_visible=True),
        ]
        results = []
        for number in range(1, 5):
            results.append(await self.service.process_frame(
                self.camera, self.session, number, FRAME, ACTIVATION + timedelta(seconds=number)
            ))
        self.assertIsNone(results[2])
        self.assertEqual(results[3].event_type, EventType.THREAT_DETECTED)
        self.assertEqual(results[3].metadata["verification"], "confirmed")
        self.assertEqual(self.repository.persist_weapon_event.await_count, 2)
        self.assertEqual(self.repository.persist_weapon_event.await_args.args[1].severity, "high")

    async def test_failed_write_retries_same_candidate_without_consuming_frame(self):
        self.detector.analyze.return_value = semantic_result()
        self.repository.persist_weapon_event.side_effect = [RepositoryError("offline"), None, None]
        with self.assertRaises(RepositoryError):
            await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        await self.service.process_frame(
            self.camera, self.session, 2, FRAME, ACTIVATION + timedelta(seconds=1)
        )
        self.assertEqual(self.repository.persist_weapon_event.await_args_list[0].args,
                         self.repository.persist_weapon_event.await_args_list[1].args)
        self.assertEqual(self.repository.persist_weapon_event.await_args_list[2].args[0].metadata["verification"],
                         "confirmed")

    async def test_analyzer_failure_and_invalid_results_do_not_emit(self):
        self.detector.analyze.side_effect = WeaponDetectionError("bad output")
        with self.assertRaises(WeaponDetectionError):
            await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        self.repository.persist_weapon_event.assert_not_awaited()
        self.assertEqual(self.service.status()["analysis_status"], "analysis_failed")
        with self.assertRaises(ValueError):
            semantic_result(analysis_executed=False)
        with self.assertRaises(ValueError):
            semantic_result(weapon_visible="true")

    def test_remote_or_credentialed_ollama_is_rejected(self):
        for url in ("http://example.com:11434", "http://user:pass@localhost:11434"):
            with self.assertRaises(ValueError):
                SemanticWeaponDetector(url, "qwen3-vl:8b", 10, 4096)

    def test_strict_json_is_read_from_qwen_thinking_when_content_is_empty(self):
        client = Mock()
        client.get.return_value.json.return_value = {"models": [{"name": "qwen3-vl:8b", "digest": "abc"}]}
        client.post.return_value.json.return_value = {
            "message": {"content": "", "thinking": json.dumps(semantic_result().model_dump())}
        }
        with patch("services.weapons.semantic.httpx.Client") as factory:
            factory.return_value.__enter__.return_value = client
            detector = SemanticWeaponDetector("http://localhost:11434", "qwen3-vl:8b", 10, 4096)
            self.assertTrue(detector.analyze(FRAME).weapon_visible)
            self.assertEqual(detector.model_version, "abc")
            client.post.return_value.json.return_value["message"]["thinking"] = "not json"
            with self.assertRaises(WeaponDetectionError):
                detector.analyze(FRAME)

    async def test_threat_requires_two_threatening_samples(self):
        self.detector.analyze.return_value = semantic_result(threatening_action_visible=True)
        first = await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        second = await self.service.process_frame(
            self.camera, self.session, 2, FRAME, ACTIVATION + timedelta(seconds=1)
        )
        self.assertEqual(first.event_type, EventType.WEAPON_DETECTED)
        self.assertEqual(second.event_type, EventType.THREAT_DETECTED)

    async def test_snapshot_capacity_failure_is_explicit(self):
        self.service._snapshot_limit = 1
        self.detector.analyze.return_value = semantic_result()
        await self.service.process_frame(self.camera, self.session, 1, FRAME, ACTIVATION)
        with self.assertRaisesRegex(WeaponDetectionError, "capacity"):
            await self.service.process_frame(
                self.camera, self.session, 2, FRAME, ACTIVATION + timedelta(seconds=1)
            )
        self.assertEqual(self.repository.persist_weapon_event.await_count, 1)


if __name__ == "__main__":
    unittest.main()
