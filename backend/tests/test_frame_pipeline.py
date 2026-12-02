import asyncio
import base64
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import cv2
import psycopg

from app import db
from app.config import Settings
from app.frame_pipeline import rule_signature
from app.monitor import Monitor
from app.ollama_client import OllamaError
from app.video import encode_jpeg
from tests.pg_support import PostgresFixture, requires_postgres


@requires_postgres
class FramePipelineTests(PostgresFixture, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder = Path(self.tmp.name)
        (folder / "snapshots").mkdir()
        self.settings = Settings(_env_file=None, data_dir=folder, object_tiles_enabled=False, rule_confirmations=1)
        self.source = SimpleNamespace(status=lambda: {"connected": False, "generation": 1})
        self.detector = SimpleNamespace(enabled=True, error=None, supports=lambda labels: True,
                                        detect_sample=AsyncMock(return_value=({"person": 7}, [])))
        self.ollama = SimpleNamespace(
            model="test", model_version="digest",
            chat=AsyncMock(return_value=json.dumps({
                "people_count": 7, "summary": "A group is visible.",
                "rules": [{"id": 1, "triggered": True, "evidence": "Visible group", "observed_count": 4}],
            })),
        )
        with patch("app.monitor.get_settings", return_value=self.settings):
            self.monitor = Monitor(self.source, self.ollama, asyncio.Semaphore(5),
                                   SimpleNamespace(broadcast=AsyncMock()), self.detector,
                                   SimpleNamespace(), SimpleNamespace())
        self.addAsyncCleanup(self.monitor.close)
        self.pipeline = self.monitor.pipeline
        self.frame = np.zeros((64, 64, 3), np.uint8)
        self.rule = db.add_rule("Men", "at least 3 males", ["alarm"], None, 120)

    async def start_pipeline(self):
        task = asyncio.create_task(self.pipeline.run())
        self.addAsyncCleanup(self.cancel, task)
        return task

    async def cancel(self, task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def wait_for(self, predicate, timeout=10):
        async with asyncio.timeout(timeout):
            while not predicate():
                await asyncio.sleep(0.01)

    def enqueue(self, captured_at=None, source_key="source-one", frame=None):
        return db.enqueue_frame_analysis(1, captured_at or time.time() - 3, 8.0, "file", "v1",
                                         encode_jpeg(self.frame if frame is None else frame), source_key=source_key)

    def prepare(self, job_id):
        rules = self.pipeline.rules()
        db.prepare_frame_batch(job_id, rules, rule_signature(rules), self.pipeline.required(rules))

    def finish(self, component, result):
        job = db.claim_frame_component(component)
        self.assertIsNotNone(job)
        self.assertTrue(db.finish_frame_component(job, component, {**result, "completed_at": time.time()}))
        return job

    async def test_no_rules_analyzes_scene_and_drains_without_alerts(self):
        db.delete_rule(self.rule["id"])

        async def chat(messages, schema):
            self.assertIn("No monitoring rules", messages[1]["content"])
            self.assertEqual(schema["properties"]["rules"]["maxItems"], 0)
            self.assertNotIn("RuleVerdict", schema.get("$defs", {}))
            return json.dumps({"people_count": 2, "summary": "Two people stand in a hallway.", "rules": []})

        self.ollama.chat.side_effect = chat
        job_id = self.enqueue()
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
        result = json.loads(self.shared.query(
            "SELECT result FROM monitoring.frame_analysis_jobs WHERE id=%s", (job_id,))[0][0])
        self.assertEqual(result["rules"], [])
        self.assertIn("Two people stand", result["summary"])
        self.assertEqual(db.list_events(), [])
        self.assertEqual(self.pipeline.errors, {})

    async def test_face_only_scene_call_uses_empty_rule_contract(self):
        job = {"rules": json.dumps([{
            **self.rule, "ref_image": "reference.jpg", "ref_kind": "face",
        }]), "frame_jpeg": encode_jpeg(self.frame), "captured_at": time.time(), "position": 0}
        self.ollama.chat.return_value = json.dumps({
            "people_count": 2, "summary": "Two people stand in a hallway.", "rules": [],
        })
        result = await self.pipeline._ollama(job, self.frame)
        messages, schema = self.ollama.chat.call_args.args
        self.assertIn("No monitoring rules", messages[1]["content"])
        self.assertEqual(schema["properties"]["rules"]["maxItems"], 0)
        self.assertEqual(result["rules"], {})

    async def test_invented_rule_ids_remain_errors_when_no_rules_exist(self):
        job = {"rules": "[]", "frame_jpeg": encode_jpeg(self.frame),
               "captured_at": time.time(), "position": 0}
        with self.assertRaisesRegex(OllamaError, "every rule ID exactly once"):
            await self.pipeline._ollama(job, self.frame)

    async def test_yolo_and_face_finish_while_ollama_waits_then_join_after_eof(self):
        release = asyncio.Event()
        started = asyncio.Event()

        async def chat(*args):
            started.set()
            await release.wait()
            return json.dumps({"people_count": 7, "summary": "Visible group",
                               "rules": [{"id": 1, "triggered": True, "evidence": "Group", "observed_count": 4}]})

        self.ollama.chat.side_effect = chat
        self.pipeline.face_service = SimpleNamespace(prepare_frame=AsyncMock(return_value=[]))
        job_id = self.enqueue()
        await self.start_pipeline()
        await started.wait()
        await self.wait_for(lambda: db.frame_component_results(job_id).get("face", {}).get("state") == "completed")
        self.assertEqual(db.frame_component_results(job_id)["yolo"]["state"], "completed")
        self.assertEqual(db.list_events(), [])
        self.assertEqual(db.frame_analysis_queue_status()["completed"], 0)
        release.set()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
        event = db.list_events()[0]
        self.assertEqual(event["frame_job_id"], job_id)
        self.assertGreaterEqual(event["alert_delay_seconds"], 3)
        self.assertIn("Captured", event["message"])
        result = json.loads(self.shared.query("SELECT result FROM monitoring.frame_analysis_jobs")[0][0])
        self.assertEqual(result["required"], ["face", "ollama", "yolo"])
        self.assertEqual(result["people_count"], 7)
        self.assertIn("person: 7", result["summary"])
        self.assertIn("Reference-face checks", result["summary"])
        self.assertEqual(result["detections"]["counts"], {"person": 7})
        self.assertEqual(db.frame_component_results(job_id), {})

    async def test_later_completed_frame_does_not_hold_ollama_workers_or_alert_out_of_order(self):
        first_frame = np.zeros((64, 64, 3), np.uint8)
        first = self.enqueue(frame=first_frame)
        second = self.enqueue(frame=np.full((64, 64, 3), 255, np.uint8))
        first_image = base64.b64encode(encode_jpeg(first_frame)).decode()
        release = asyncio.Event()
        original = self.ollama.chat.return_value

        async def chat(messages, schema):
            # Workers run in parallel, so block by frame content rather than by call order.
            if first_image in messages[1]["images"]:
                await release.wait()
            return original

        self.ollama.chat.side_effect = chat
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_component_results(second).get("ollama", {}).get("state") == "completed"
                            and self.pipeline.active["ollama"] == 1)
        self.assertEqual(db.list_events(), [])
        self.assertEqual(self.pipeline.active["ollama"], 1)
        release.set()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 2)
        self.assertEqual(len(db.list_events()), 1)  # cooldown, not duplicated by the later frame
        self.assertEqual(db.list_events()[0]["frame_job_id"], first)

    async def test_bare_male_count_uses_equality_even_when_model_claims_positive(self):
        self.shared.execute("UPDATE monitoring.rules SET instruction='Alert me if there is 2 male persons'")
        self.settings.rule_confirmations = 2
        original = json.loads(self.ollama.chat.return_value)
        original["rules"][0]["observed_count"] = 3
        self.ollama.chat.return_value = json.dumps(original)
        self.enqueue()
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
        self.assertEqual(db.list_events(), [])
        original["rules"][0]["observed_count"] = 2
        self.ollama.chat.return_value = json.dumps(original)
        self.enqueue()
        self.enqueue()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 3)
        self.assertEqual(len(db.list_events()), 1)
        self.assertIn("exactly 2 male-presenting people", db.list_events()[0]["message"])

    async def test_component_retry_preserves_completed_yolo_and_face_results(self):
        self.pipeline.face_service = SimpleNamespace(prepare_frame=AsyncMock(return_value=[]))
        self.ollama.chat.side_effect = [RuntimeError("model unavailable"), self.ollama.chat.return_value]
        job_id = self.enqueue()
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_component_results(job_id).get("ollama", {}).get("error") is not None)
        self.shared.execute("UPDATE monitoring.frame_components SET retry_at=0")
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
        self.assertEqual(self.detector.detect_sample.await_count, 1)
        self.assertEqual(self.pipeline.face_service.prepare_frame.await_count, 1)
        self.assertEqual(self.ollama.chat.await_count, 2)

    async def test_face_keeps_source_resolution_while_ollama_uses_image_limit(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.pipeline.face_service = SimpleNamespace(prepare_frame=AsyncMock(return_value=[]))
        self.enqueue()
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
        face_frame = self.pipeline.face_service.prepare_frame.call_args.args[0]
        self.assertEqual(face_frame.shape, (720, 1280, 3))
        messages = self.ollama.chat.call_args.args[0]
        image = cv2.imdecode(np.frombuffer(base64.b64decode(messages[1]["images"][0]), np.uint8),
                             cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (432, 768, 3))

    async def test_transient_claim_failure_does_not_stop_independent_workers(self):
        self.enqueue()
        real_claim = db.claim_frame_component
        failed = False

        def claim(component):
            nonlocal failed
            if not failed:
                failed = True
                raise psycopg.OperationalError("database is temporarily unavailable")
            return real_claim(component)

        with patch("app.frame_pipeline.db.claim_frame_component", side_effect=claim):
            task = await self.start_pipeline()
            await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
            self.assertFalse(task.done())

    async def test_rule_change_invalidates_old_component_result_without_repeating_yolo(self):
        job_id = self.enqueue()
        self.prepare(job_id)
        self.finish("yolo", {"counts": {"person": 7}, "people": []})
        old = db.claim_frame_component("ollama")
        self.shared.execute("UPDATE monitoring.rules SET instruction='at least 8 males' WHERE id=%s",
                            (self.rule["id"],))
        self.prepare(job_id)
        self.assertFalse(db.finish_frame_component(old, "ollama", {"scene": {}, "rules": {}}))
        self.assertEqual(db.frame_component_results(job_id)["yolo"]["state"], "completed")
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
        self.assertEqual(db.list_events(), [])
        self.assertEqual(self.detector.detect_sample.await_count, 0)

    async def test_restart_recovers_only_unfinished_component(self):
        job_id = self.enqueue()
        self.prepare(job_id)
        self.finish("yolo", {"counts": {"person": 7}, "people": []})
        self.assertIsNotNone(db.claim_frame_component("ollama"))
        with self.shared.owned_store() as owner:
            owner.recover_interrupted()
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 1)
        self.assertEqual(self.detector.detect_sample.await_count, 0)
        self.assertEqual(len(db.list_events()), 1)

    async def test_duplicate_join_after_event_commit_does_not_repeat_alert(self):
        job_id = self.enqueue()
        self.prepare(job_id)
        self.finish("yolo", {"counts": {"person": 7}, "people": []})
        self.finish("ollama", {"scene": {"people_count": 7, "summary": "Group"},
                               "rules": {str(self.rule["id"]): [True, "Four men", 4]}})
        job = db.unfinished_frame_jobs()[0]
        components = db.frame_component_results(job_id)
        with patch("app.frame_pipeline.db.complete_frame_analysis", side_effect=RuntimeError("disk busy")):
            with self.assertRaisesRegex(RuntimeError, "disk busy"):
                await self.pipeline._join(job, components)
        self.assertEqual(len(db.list_events()), 1)
        await self.pipeline._join(job, components)
        self.assertEqual(len(db.list_events()), 1)
        self.assertEqual(db.frame_analysis_queue_status()["completed"], 1)

    async def test_source_session_does_not_share_confirmation_streak(self):
        self.settings.rule_confirmations = 2
        self.enqueue(source_key="old-source")
        self.enqueue(source_key="new-source")
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 2)
        self.assertEqual(db.list_events(), [])

    async def test_fast_components_continue_beyond_dispatch_page_while_ollama_is_blocked(self):
        release = asyncio.Event()
        original = self.ollama.chat.return_value

        async def chat(*args):
            await release.wait()
            return original

        self.ollama.chat.side_effect = chat
        self.pipeline.face_service = SimpleNamespace(prepare_frame=AsyncMock(return_value=[]))
        last_id = 0
        for _ in range(35):
            last_id = self.enqueue()
        await self.start_pipeline()
        await self.wait_for(lambda: all(
            db.frame_component_results(last_id).get(name, {}).get("state") == "completed" for name in ("face", "yolo")))
        self.assertEqual(self.pipeline.active["ollama"], 5)
        self.assertEqual(db.frame_analysis_queue_status()["completed"], 0)
        release.set()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 35, timeout=5)

    async def test_saved_yolo_count_alert_does_not_wait_for_ollama_after_eof(self):
        count_rule = db.add_rule("Crowd", "more than 5 people", ["alarm"], None, 120)
        release = asyncio.Event()
        original = self.ollama.chat.return_value
        data = json.loads(original)
        data["rules"].append({"id": 2, "triggered": True, "evidence": "Seven people", "observed_count": 7})

        async def chat(*args):
            await release.wait()
            return json.dumps(data)

        self.ollama.chat.side_effect = chat
        self.enqueue(captured_at=time.time() - 5)
        last = self.enqueue(captured_at=time.time() - 2)
        await self.start_pipeline()
        await self.wait_for(lambda: len(db.list_events()) == 1)
        self.assertEqual(db.list_events()[0]["rule_id"], count_rule["id"])
        self.assertEqual(db.list_events()[0]["frame_job_id"], last)
        self.assertEqual(db.frame_analysis_queue_status()["completed"], 0)
        release.set()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 2)

    async def test_pipeline_starts_five_pure_ollama_workers_plus_dedicated_components(self):
        with patch.object(self.pipeline, "_dispatch", new=AsyncMock()), \
                patch.object(self.pipeline, "_worker", new=AsyncMock()) as worker:
            await self.pipeline.run()
        self.assertEqual([call.args[0] for call in worker.await_args_list],
                         ["yolo", "face", "ollama", "ollama", "ollama", "ollama", "ollama"])

    async def test_enhancement_only_face_score_remains_possible_review_not_strong_match(self):
        from app.ollama_client import b64
        db.delete_rule(self.rule["id"])
        face_rule = db.add_rule("Person", "alert if this person appears", ["alarm"], "reference.jpg", 120, ref_kind="face")
        self.ollama.chat.return_value = json.dumps({"people_count": 7, "summary": "Group", "rules": []})
        crop = b64(encode_jpeg(self.frame))
        self.pipeline._face = AsyncMock(return_value={"rules": {str(face_rule["id"]): {
            "score": 0.8, "original_score": 0.2, "reason": "Enhancement-assisted suggestion",
            "face_crop": crop, "ref_crop": crop, "enhanced_crop": crop,
        }}})
        self.enqueue()
        self.enqueue()
        await self.start_pipeline()
        await self.wait_for(lambda: db.frame_analysis_queue_status()["completed"] == 2)
        event = db.list_events()[0]
        self.assertEqual(event["kind"], "face_possible")
        self.assertEqual(event["review"], "pending")
        self.assertTrue((self.settings.data_dir / "snapshots" / event["face_crop"]).exists())
        self.assertTrue((self.settings.data_dir / "snapshots" / event["enhanced_crop"]).exists())


if __name__ == "__main__":
    unittest.main()
