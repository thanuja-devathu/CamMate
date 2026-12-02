import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import cv2

from app import db
from app.config import Settings
from app.detector import Detector
from app.fastrules import (VEHICLE_LABELS, face_rule_limitation, parse_count_rule, parse_visual_count_rule,
                          presence_label, single_frame_limitation)
from app.monitor import Monitor, _count_evidence, frame_tiles
from app.rule_plan import (DETECTOR_COUNT, OBJECT_SEARCH, PERSON_DETAIL, SCENE, TEMPORAL, VISUAL_COUNT,
                           classify_rule)
from app.ollama_client import OllamaClient, OllamaError
from app.video import FrameSnapshot, VideoSource
from tests.pg_support import PostgresFixture, requires_postgres


def rule(instruction="more than 1 person", ref_image=None):
    return {"id": 7, "name": "Test", "instruction": instruction, "ref_image": ref_image,
            "enabled": True, "cooldown": 120, "actions": []}


def response(triggered=True, **changes):
    data = {"people_count": 2, "summary": "Two people visible",
            "rules": [{"id": 1, "evidence": "Two people visible", "observed_count": 2, "triggered": triggered}]}
    data.update(changes)
    return json.dumps(data)


class CountRulesTests(unittest.TestCase):
    def test_count_alert_explains_the_observed_people_and_rule_condition(self):
        comparison = parse_visual_count_rule("alert when more than 2 males")
        self.assertEqual(
            _count_evidence(comparison, 3),
            "Estimated in this image: 3 people who appear male-presenting. "
            "Alert condition: more than 2 male-presenting people.",
        )
        comparison = parse_visual_count_rule("more than 5 people")
        self.assertEqual(
            _count_evidence(comparison, 6),
            "Estimated in this image: 6 people. Alert condition: more than 5 people.",
        )

    def test_supported_comparisons(self):
        for text, op, n in [
            ("alert me when more than 5 people are visible", "gt", 5),
            ("at least two people", "ge", 2),
            ("no more than 5 people", "le", 5),
            ("not less than 2 people", "ge", 2),
            ("people count >= 2", "ge", 2),
            ("2 or fewer people", "le", 2),
            ("exactly zero people", "eq", 0),
        ]:
            with self.subTest(text=text):
                parsed = parse_count_rule(text)
                self.assertIsNotNone(parsed)
                self.assertEqual((parsed.op, parsed.n), (op, n))

    def test_bare_counts_mean_exactly_the_requested_number(self):
        for text, label in (
            ("Alert me if there is 2 male persons", "male-presenting people"),
            ("2 males", "male-presenting people"),
            ("two males", "male-presenting people"),
            ("2 females", "female-presenting people"),
            ("2 female persons", "female-presenting people"),
            ("2 people are visible", "person"),
        ):
            with self.subTest(text=text):
                comparison = parse_visual_count_rule(text)
                self.assertIsNotNone(comparison)
                self.assertEqual((comparison.label, comparison.op, comparison.n), (label, "eq", 2))
                self.assertFalse(comparison.matches(1))
                self.assertTrue(comparison.matches(2))
                self.assertFalse(comparison.matches(3))
        for text in ("at least 2 male persons", "2 or more males"):
            comparison = parse_visual_count_rule(text)
            self.assertEqual(comparison.op, "ge")
            self.assertTrue(comparison.matches(3))
        for text in ("-2 people", "1.5 people", "2 males and 3 females", "do not alert when 2 males"):
            self.assertIsNone(parse_visual_count_rule(text), text)

    def test_complex_or_unsupported_rules_use_vision(self):
        for text in [
            "more than 2 helmets", "a fire extinguisher is missing",
            "more than 2 red cars", "more than 2 people near the door",
            "more than 5 people or fewer than 2 people",
            "more than 5 people and no cars", "do not alert when more than 5 people",
            "more than 1.5 people", "more than -5 people",
            "more than 2 people for 10 seconds", "a person enters the room",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(parse_count_rule(text))

    def test_every_yolo_label_is_counted_by_the_detector_not_the_model(self):
        from app.fastrules import COCO, plural
        self.assertEqual(len(COCO), 80)
        for label in COCO:
            for n in (2, 1):
                with self.subTest(label=label, n=n):
                    parsed = parse_count_rule(f"more than 3 {plural(label, 2)}")
                    self.assertEqual((parsed.label, parsed.n), (label, 3))
        self.assertEqual(parse_count_rule("at least 2 cell phones").label, "cell phone")

    def test_objects_outside_yolo_and_ambiguous_words_go_to_the_model(self):
        for text in ("more than 3 helmets", "more than 3 bikes", "more than 3 bags", "more than 3 tables"):
            with self.subTest(text=text):
                self.assertIsNone(parse_count_rule(text))
        from app.fastrules import looks_like_count
        self.assertTrue(looks_like_count("more than 3 helmets"))
        self.assertFalse(looks_like_count("a helmet is visible"))

    def test_vehicles_are_not_just_cars(self):
        parsed = parse_count_rule("more than 2 vehicles")
        self.assertEqual(parsed.labels, VEHICLE_LABELS)
        self.assertEqual(parsed.count({"car": 1, "bus": 1, "truck": 2, "person": 20}), 4)
        self.assertTrue(parsed.matches(4))

    def test_explicit_temporal_rules_are_flagged_but_visible_states_are_not(self):
        for instruction in ("a person enters the room", "someone is running", "more than 2 people for ten seconds"):
            self.assertIsNotNone(single_frame_limitation(instruction))
        for instruction in ("a person is visible near the entrance", "a red car", "more than 2 vehicles",
                            "a second person is visible", "a speed limit sign", "a person wearing running shoes"):
            self.assertIsNone(single_frame_limitation(instruction))

    def test_visual_subject_counts_preserve_qualifiers_and_comparisons(self):
        for text, subject, operator, threshold in [
            ("if there are more than 3 females then trigger an alert", "female-presenting people", "gt", 3),
            ("women count >= 4", "female-presenting people", "ge", 4),
            ("at least two helmets", "helmets", "ge", 2),
            ("no more than 5 red cars", "red cars", "le", 5),
            ("2 or fewer people near the door", "people near the door", "le", 2),
        ]:
            with self.subTest(text=text):
                parsed = parse_visual_count_rule(text)
                self.assertIsNotNone(parsed)
                self.assertEqual((parsed.label, parsed.op, parsed.n), (subject, operator, threshold))
        for text in ("more than 3 women and no men", "more than 3 people or fewer than 2",
                     "do not alert when more than 3 women", "more than 1.5 helmets", "more than -3 women"):
            self.assertIsNone(parse_visual_count_rule(text), text)
        self.assertEqual(parse_count_rule("if total people are greater than 5 then trigger an alert").n, 5)

    def test_presence_corroboration_does_not_rewrite_negative_or_complex_rules(self):
        self.assertEqual(presence_label("someone with tie"), "tie")
        self.assertEqual(presence_label("a tie is visible"), "tie")
        for text in ("no tie is visible", "someone without a tie", "a red tie is visible",
                     "someone with tie and a hat", "more than 3 ties are visible"):
            self.assertIsNone(presence_label(text))


class FaceRuleWordingTests(unittest.TestCase):
    def test_natural_presence_phrasing_is_accepted(self):
        for text in ("alert if this person comes in", "alert me when this person shows up", "notify me if you see this person",
                     "tell me when this person is spotted", "whenever this person appears in the camera feed",
                     "alert me if this person arrives", "alert if this man enters the frame", "recognize this person"):
            self.assertIsNone(face_rule_limitation(text), text)

    def test_extra_conditions_negation_and_counts_are_still_rejected(self):
        for text in ("alert if this person is not visible", "alert if this person and more than 3 people are here",
                     "alert if this person is wearing a red shirt", "alert when this person is near the door",
                     "alert if this person comes in after 9 pm", "alert if nobody comes in"):
            self.assertIsNotNone(face_rule_limitation(text), text)


@requires_postgres
class MonitorTests(PostgresFixture, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(_env_file=None, data_dir=Path(self.tmp.name), instant_hold_seconds=0)
        self.source = SimpleNamespace(status=lambda: {"connected": True},
                                      latest=lambda: (1, np.zeros((32, 32, 3), dtype=np.uint8)))
        self.detector = SimpleNamespace(enabled=True, counts=lambda: {"person": 2},
                                        describe=lambda: "person: 2", supports=lambda labels: True,
                                        measure=lambda frame: None, detect=lambda frame: None)
        self.ollama = SimpleNamespace(chat=AsyncMock(return_value=response()))
        with patch("app.monitor.get_settings", return_value=self.settings):
            self.monitor = Monitor(self.source, self.ollama, asyncio.Lock(), SimpleNamespace(),
                                   self.detector, SimpleNamespace(), SimpleNamespace())
        self.addAsyncCleanup(self.monitor.close)
        self.monitor.fire = AsyncMock()
        self.frame = self.source.latest()[1]

    async def tick(self, r):
        with patch("app.monitor.db.list_rules", return_value=[r]), \
                patch("app.monitor.db.get_rule", return_value=r):
            await self.monitor._instant_tick()

    async def test_fresh_supported_count_fires_without_a_model_call(self):
        await self.tick(rule())
        self.ollama.chat.assert_not_awaited()
        self.monitor.fire.assert_awaited_once()

    async def test_gaps_interrupt_count_hold(self):
        self.settings.instant_hold_seconds = 2
        await self.tick(rule())
        self.monitor.rule_state[7]["since"] -= 10
        self.monitor._last_instant_check -= 10
        await self.tick(rule())
        self.monitor.fire.assert_not_awaited()

    async def test_unavailable_detector_never_fires_and_restarts_the_hold(self):
        self.settings.instant_hold_seconds = 2
        await self.tick(rule())
        self.detector.counts = lambda: None
        await self.tick(rule())
        self.detector.counts = lambda: {"person": 2}
        await self.tick(rule())
        self.monitor.fire.assert_not_awaited()
        self.assertLess(time.monotonic() - self.monitor.rule_state[7]["since"], 1)

    async def test_unsupported_labels_are_left_to_the_model_pipeline(self):
        self.detector.supports = lambda labels: False
        await self.tick(rule())
        self.monitor.fire.assert_not_awaited()
        self.assertNotIn(7, self.monitor.rule_state)

    async def test_cooldown_blocks_a_repeat_count_alert(self):
        await self.tick(rule())
        await self.tick(rule())
        self.monitor.fire.assert_awaited_once()

    async def test_disconnected_source_interrupts_count_rules(self):
        await self.tick(rule())
        self.monitor.rule_state[7]["streak"] = 1
        self.source.status = lambda: {"connected": False}
        await self.tick(rule())
        self.assertEqual(self.monitor.rule_state[7]["streak"], 0)
        self.assertIn("disconnected", self.monitor.rule_state[7]["reason"])

    async def test_sampling_persists_every_sampled_frame_and_reset_keeps_pending_work(self):
        frame = self.frame
        snapshots = [
            FrameSnapshot(frame, "file", "test", None, index, float(index), 1)
            for index in (1, 2, 3)
        ]
        current = iter(snapshots)
        self.source.chat_snapshot = lambda: next(current, None)
        self.settings.monitor_sample_fps = 20
        sampler = asyncio.create_task(self.monitor._sample_frames())
        self.addAsyncCleanup(self._cancel_task, sampler)

        async with asyncio.timeout(1):
            while db.frame_analysis_queue_status()["pending"] < 3:
                await asyncio.sleep(0.01)
        self.monitor.reset()
        self.assertEqual(db.frame_analysis_queue_status()["pending"], 3)
        self.assertIsNone(self.monitor.status()["analysis_frame"])

    async def test_sampling_uses_configured_one_fps_interval(self):
        self.settings.monitor_sample_fps = 2
        times = []

        def capture():
            times.append(time.monotonic())
            return FrameSnapshot(self.frame, "stream", "test", None, 0, times[-1], 1)

        self.source.chat_snapshot = capture
        sampler = asyncio.create_task(self.monitor._sample_frames())
        self.addAsyncCleanup(self._cancel_task, sampler)
        async with asyncio.timeout(2):
            while len(times) < 2:
                await asyncio.sleep(0.02)
        self.assertGreaterEqual(times[1] - times[0], 0.45)
        self.assertLess(times[1] - times[0], 0.8)

    async def test_sampling_preserves_face_resolution_beyond_vlm_limit(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        snapshot = FrameSnapshot(frame, "file", "test", None, 1, time.time(), 1)
        self.source.chat_snapshot = lambda: snapshot
        sampler = asyncio.create_task(self.monitor._sample_frames())
        self.addAsyncCleanup(self._cancel_task, sampler)
        async with asyncio.timeout(2):
            while db.frame_analysis_queue_status()["pending"] < 1:
                await asyncio.sleep(0.01)
        jpeg = bytes(self.shared.query("SELECT frame_jpeg FROM monitoring.frame_analysis_jobs")[0][0])
        saved = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(saved.shape, frame.shape)

    async def test_run_starts_independent_pipeline(self):
        self.settings.monitor_analysis_workers = 5
        with patch.object(self.monitor, "_instant_run", new=AsyncMock()), \
                patch.object(self.monitor, "_sample_frames", new=AsyncMock()), \
                patch.object(self.monitor.pipeline, "run", new=AsyncMock()) as workers:
            await self.monitor.run()
        self.assertEqual(workers.await_count, 1)
        self.assertEqual(self.monitor.pipeline.status()["workers"], {"yolo": 1, "face": 1, "ollama": 5})

    @staticmethod
    async def _cancel_task(task):
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def test_processing_preview_selects_oldest_active_frame(self):
        self.monitor._processing_frames = {
            18: {"frame_jpeg": b"later", "captured_at": 200, "position": 20, "stage": "Ollama"},
            14: {"frame_jpeg": b"earlier", "captured_at": 100, "position": 10, "stage": "YOLO"},
        }
        self.assertEqual(
            self.monitor.processing_frame_status(),
            {
                "id": 14,
                "captured_at": 100,
                "position": 10,
                "stage": "YOLO",
                "workers_active": 2,
                "state": "processing",
                "components": {},
            },
        )
        self.assertEqual(self.monitor.processing_frame_jpeg(14), b"earlier")
        self.assertIsNone(self.monitor.processing_frame_jpeg(18 + 1))

    async def test_workers_can_be_recreated_after_shutdown(self):
        first = await self.monitor._face_call(threading.current_thread)
        await self.monitor._vision_call(threading.current_thread)
        await self.monitor.close()
        self.assertFalse(first.is_alive())
        second = await self.monitor._face_call(threading.current_thread)
        self.assertIsNot(first, second)

    def test_rules_are_classified_by_the_evidence_they_need(self):
        for text, kind in [("Alert me when more than 5 people are visible", DETECTOR_COUNT),
                           ("more than 2 females", VISUAL_COUNT),
                           ("a person holding a gun or other weapon", PERSON_DETAIL),
                           ("alert me if anyone is not wearing a helmet", PERSON_DETAIL),
                           ("Detect if there is a harmful weapon is detected", OBJECT_SEARCH),
                           ("there is a knife", OBJECT_SEARCH), ("fire in the room", OBJECT_SEARCH),
                           ("the door is open", SCENE), ("a person entered the room", TEMPORAL)]:
            with self.subTest(text=text):
                self.assertEqual(classify_rule(text).kind, kind)

    def test_frame_tiles_overlap_and_cover_the_frame(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        with patch("app.monitor.encode_jpeg", side_effect=lambda image, side, quality: image.shape) as encode:
            shapes = frame_tiles(frame, 768, 80)
        self.assertEqual(shapes, [(57, 114, 3)] * 4)
        self.assertEqual(encode.call_count, 4)

    async def test_reference_missing_is_error_not_negative_verdict(self):
        with self.assertRaisesRegex(OllamaError, "Reference image missing"):
            await self.monitor._eval_ref_rule(b"frame", rule(ref_image="missing.jpg"))

    async def test_reference_string_false_is_rejected(self):
        import cv2
        refs = self.settings.data_dir / "refs"
        refs.mkdir()
        cv2.imwrite(str(refs / "ref.jpg"), self.frame)
        self.ollama.chat.return_value = '{"evidence":"No match","match":"false"}'
        with self.assertRaises(OllamaError):
            await self.monitor._eval_ref_rule(b"frame", rule(ref_image="ref.jpg"))


class DetectorTests(unittest.TestCase):
    def test_previous_source_detections_are_not_reused(self):
        source = VideoSource()
        source.connected = True
        with patch("app.detector.get_settings", return_value=Settings(_env_file=None)):
            detector = Detector(source)
        detector.ready = True
        detector._dets = [("person", 0.9, 0, 0, 1, 1)]
        detector._stamp = time.monotonic()
        detector._source_generation = source.status()["generation"]
        detector._source_connection_generation = source.status()["connection_generation"]
        self.assertEqual(detector.counts(), {"person": 1})
        source.close()
        source.connected = True
        self.assertIsNone(detector.counts())


class ModelCapabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_text_only_ocr_or_unreachable_model_is_explicit_error(self):
        for health in [
            {"reachable": False, "model_available": False, "vision": False, "error": "connection failed"},
            {"reachable": True, "model_available": False, "vision": False, "error": None},
            {"reachable": True, "model_available": True, "vision": False, "error": None},
            {"reachable": True, "model_available": True, "vision": True, "error": "OCR-oriented model"},
        ]:
            with self.subTest(health=health):
                with patch("app.ollama_client.get_settings", return_value=Settings(_env_file=None)):
                    client = OllamaClient()
                try:
                    client.health = AsyncMock(return_value=health)
                    with self.assertRaises(OllamaError):
                        await client.chat([])
                finally:
                    await client.aclose()


if __name__ == "__main__":
    unittest.main()
