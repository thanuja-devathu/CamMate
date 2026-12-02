import asyncio
import base64
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import psycopg
from fastapi.testclient import TestClient
from psycopg.errors import UniqueViolation

from app import db
from app.config import Settings
from app.monitor import Monitor
from app.postgres_queue import PostgresFrameQueue
from app.video import encode_jpeg
from core.database import PostgresDatabase
from core.auth import Principal, UserRole
from core.monitoring_lease import MonitoringLeaseError
from tests.pg_support import PostgresTestCase, requires_postgres, shared


@requires_postgres
class PostgresFrameQueueTests(PostgresTestCase):
    @classmethod
    def setUpClass(cls):
        shared_database = shared()
        cls.settings = shared_database.settings
        cls.database = shared_database.database
        cls.queue = PostgresFrameQueue(cls.database)
        cls.store = shared_database.store

    def enqueue(self):
        return self.queue.enqueue_frame_analysis(1, 100.0, 2.0, "file", "test", b"frame",
                                                  source_key="source", metadata={"frame_number": 2})

    def test_components_remain_independent_and_completed_jobs_release_frame(self):
        job_id = self.enqueue()
        self.queue.prepare_frame_batch(job_id, [], "signature", {"yolo", "face", "ollama"})
        for component in ("face", "yolo", "ollama"):
            job = self.queue.claim_frame_component(component)
            self.assertEqual(job["id"], job_id)
            self.assertEqual(job["frame_jpeg"], b"frame")
            self.assertTrue(self.queue.finish_frame_component(job, component, {"value": component}))
        self.assertEqual(set(self.queue.frame_component_results(job_id)), {"yolo", "face", "ollama"})
        self.queue.complete_frame_analysis(job_id, {"summary": "done"})
        self.assertEqual(self.queue.frame_component_results(job_id), {})
        self.assertEqual(self.queue.frame_analysis_queue_status()["pending_bytes"], 0)
        self.assertEqual(self.queue.frame_analysis_queue_status()["completed"], 1)

    def test_concurrent_workers_claim_distinct_jobs(self):
        ids = [self.enqueue() for _ in range(5)]
        for job_id in ids:
            self.queue.prepare_frame_batch(job_id, [], "signature", {"ollama"})
        with ThreadPoolExecutor(max_workers=5) as executor:
            jobs = list(executor.map(lambda _: self.queue.claim_frame_component("ollama"), range(5)))
        self.assertEqual({job["id"] for job in jobs}, set(ids))
        self.assertIsNone(self.queue.claim_frame_component("ollama"))

    def test_owner_takeover_fences_old_transactions_and_waits_for_inflight_work(self):
        old = PostgresDatabase(self.settings)
        new = PostgresDatabase(self.settings)
        old.open()
        new.open()
        try:
            old.acquire_monitoring_lease()
            with self.assertRaises(MonitoringLeaseError):
                new.acquire_monitoring_lease()
            started = threading.Event()

            def take_over():
                started.set()
                new.acquire_monitoring_lease()

            with ThreadPoolExecutor(max_workers=1) as executor:
                with old.connection() as connection:
                    connection.execute("SELECT 1")
                    old._monitoring_lease._connection.close()
                    future = executor.submit(take_over)
                    self.assertTrue(started.wait(2))
                    time.sleep(0.2)
                    self.assertFalse(future.done())
                future.result(timeout=5)
            with self.assertRaises(MonitoringLeaseError):
                with old.connection():
                    pass
            with new.connection() as connection:
                self.assertEqual(connection.execute("SELECT 1").fetchone(), (1,))
        finally:
            old.close()
            new.close()

    def test_interrupted_work_recovers_only_under_new_owner_and_rejects_stale_results(self):
        with self.assertRaises(MonitoringLeaseError):
            self.queue.recover_interrupted()
        old = PostgresDatabase(self.settings)
        new = PostgresDatabase(self.settings)
        old.open()
        new.open()
        try:
            old.acquire_monitoring_lease()
            old_queue = PostgresFrameQueue(old)
            job_id = old_queue.enqueue_frame_analysis(1, 100, 1, "file", "test", b"frame")
            old_queue.prepare_frame_batch(job_id, [], "signature", {"yolo", "ollama"})
            yolo = old_queue.claim_frame_component("yolo")
            old_queue.finish_frame_component(yolo, "yolo", {"count": 2})
            interrupted = old_queue.claim_frame_component("ollama")
            old._monitoring_lease._connection.close()
            new.acquire_monitoring_lease()
            new_queue = PostgresFrameQueue(new)
            new_queue.recover_interrupted()
            self.assertEqual(new_queue.frame_component_results(job_id)["yolo"]["state"], "completed")
            self.assertEqual(new_queue.frame_component_results(job_id)["ollama"]["state"], "pending")
            self.assertEqual(new_queue.frames_needing_dispatch("signature", {"yolo", "ollama"}), [job_id])
            new_queue.prepare_frame_batch(job_id, [], "signature", {"yolo", "ollama"})
            retry = new_queue.claim_frame_component("ollama")
            self.assertEqual(retry["component_attempts"], interrupted["component_attempts"] + 1)
            with self.assertRaises(MonitoringLeaseError):
                old_queue.finish_frame_component(interrupted, "ollama", {"old": True})
            self.assertTrue(new_queue.finish_frame_component(retry, "ollama", {"new": True}))
        finally:
            old.close()
            new.close()

    def test_locked_job_is_skipped_without_blocking_another_worker(self):
        first, second = self.enqueue(), self.enqueue()
        for job_id in (first, second):
            self.queue.prepare_frame_batch(job_id, [], "signature", {"ollama"})
        with self.database.connection() as connection:
            connection.execute("SELECT job_id FROM monitoring.frame_components WHERE job_id=%s FOR UPDATE", (first,))
            self.assertEqual(self.queue.claim_frame_component("ollama")["id"], second)
        self.assertEqual(self.queue.claim_frame_component("ollama")["id"], first)

    def test_failed_component_retries_and_rejects_an_old_attempt(self):
        job_id = self.enqueue()
        self.queue.prepare_frame_batch(job_id, [], "signature", {"ollama"})
        first = self.queue.claim_frame_component("ollama")
        self.assertTrue(self.queue.finish_frame_component(first, "ollama", None, "model unavailable"))
        self.assertIsNone(self.queue.claim_frame_component("ollama"))
        with self.database.connection() as connection:
            connection.execute("UPDATE monitoring.frame_components SET retry_at=0 WHERE job_id=%s", (job_id,))
        retry = self.queue.claim_frame_component("ollama")
        self.assertEqual(retry["component_attempts"], 2)
        self.assertFalse(self.queue.finish_frame_component(first, "ollama", {"old": True}))
        self.assertTrue(self.queue.finish_frame_component(retry, "ollama", {"new": True}))

    def test_changed_rules_reject_stale_component_completion(self):
        job_id = self.enqueue()
        self.queue.prepare_frame_batch(job_id, [], "old", {"yolo", "ollama"})
        old = self.queue.claim_frame_component("ollama")
        self.queue.prepare_frame_batch(job_id, [], "new", {"yolo", "ollama"})
        self.assertFalse(self.queue.finish_frame_component(old, "ollama", {"old": True}))
        current = self.queue.claim_frame_component("ollama")
        self.assertEqual(current["component_signature"], "new")

    def test_batch_failure_rolls_back_the_frame_insert(self):
        with self.assertRaises(TypeError):
            self.queue.enqueue_frame_analysis(1, 100, None, "file", "test", b"frame",
                                              source_key="source", metadata={"invalid": {1}})
        self.assertEqual(self.queue.frame_analysis_queue_status()["pending"], 0)

    def test_completed_frame_queries_and_pruning_preserve_pending_jobs(self):
        complete_id, pending_id = self.enqueue(), self.enqueue()
        self.queue.prepare_frame_batch(complete_id, [], "signature", {"ollama"})
        self.queue.complete_frame_analysis(complete_id, {"summary": "done"})
        self.queue.save_frame_rule_state("source", 1, "signature", complete_id, {"streak": 2})
        self.assertEqual(self.queue.load_frame_rule_state("source", 1, "signature"), (complete_id, {"streak": 2}))
        rows = self.queue.recent_frame_analyses(99, source_generation=1)
        self.assertEqual([row["id"] for row in rows], [complete_id])
        self.assertEqual(rows[0]["result"]["summary"], "done")
        self.assertEqual(self.queue.prune_frame_analyses(101), 1)
        self.assertEqual([row["id"] for row in self.queue.unfinished_frame_jobs()], [pending_id])
        self.assertEqual(self.queue.load_frame_rule_state("source", 1, "signature"), (complete_id, {"streak": 2}))

    def test_frame_context_is_upserted_per_source(self):
        self.queue.save_frame_context(1, "first", 10, 20, 2)
        self.queue.save_frame_context(1, "next", 20, 30, 3)
        self.assertEqual(self.queue.get_frame_context(1)["context"], "next")
        self.assertIsNone(self.queue.get_frame_context(2))
        with self.assertRaises(ValueError):
            self.queue.save_frame_context(1, "", 10, 20, 2)

    def test_rules_and_alerts_preserve_formats_and_deduplicate_frames(self):
        rule = self.store.add_rule("Crowd", "more than 5 people", ["alarm"], None, 120)
        self.assertTrue(rule["enabled"])
        self.assertEqual(rule["actions"], ["alarm"])
        event = self.store.add_event(rule["id"], "Crowd", "Six people", None, ["alarm"],
                                     {"frame_job_id": 1, "source_key": "source", "review": "pending"})
        with self.assertRaises(UniqueViolation):
            self.store.add_event(rule["id"], "Crowd", "Duplicate", None, ["alarm"], {"frame_job_id": 1})
        self.store.set_event_results(event, {"alarm": "sent"})
        self.assertTrue(self.store.set_event_review(event, "confirmed"))
        self.assertEqual(self.store.frame_event(1, rule["id"])["results"], {"alarm": "sent"})
        self.assertEqual(self.store.latest_rule_event(rule["id"], "source")["review"], "confirmed")
        self.assertEqual(self.store.event_stats()["total"], 1)
        self.assertTrue(self.store.delete_event(event))
        self.assertFalse(self.store.delete_event(event))

    def test_notification_unpairing_pauses_only_matching_rules(self):
        self.store.create_link("pairing")
        self.assertTrue(self.store.pair_link("pairing", "chat", "Recipient"))
        self.assertFalse(self.store.pair_link("pairing", "other", "Other"))
        telegram = self.store.add_rule("Telegram", "person", ["telegram"], None, 10, telegram_chat_id="chat")
        ntfy = self.store.add_rule("Push", "person", ["ntfy"], None, 10, ntfy_topic="topic")
        self.store.create_ntfy_link("push", "topic")
        self.store.delete_link("pairing")
        self.assertFalse(self.store.get_rule(telegram["id"])["enabled"])
        self.assertTrue(self.store.get_rule(ntfy["id"])["enabled"])
        self.store.delete_ntfy_link("push")
        self.assertFalse(self.store.get_rule(ntfy["id"])["enabled"])

    def test_dashboard_rule_and_alert_endpoints_with_postgres_store(self):
        from app import main

        names = ("list_rules", "add_rule", "update_rule", "get_rule", "set_rule_enabled", "delete_rule",
                 "list_events", "get_event", "add_event", "delete_event")
        with ExitStack() as stack:
            for name in names:
                stack.enter_context(patch.object(db, name, getattr(self.store, name)))
            stack.enter_context(patch.dict(main.app.dependency_overrides, {
                main.require_legacy_admin: lambda: None,
                main.require_legacy_viewer: lambda: Principal("test", UserRole.ADMIN),
            }))
            stack.enter_context(patch.object(main.monitor, "invalidate_rule"))
            stack.enter_context(patch.object(main.hub, "broadcast", new_callable=AsyncMock))
            client = TestClient(main.app)
            with patch.object(db, "add_rule", side_effect=psycopg.OperationalError("database unavailable")):
                failure = client.post("/api/rules", data={
                    "name": "Crowd", "instruction": "more than 5 people", "actions": "alarm",
                })
            self.assertEqual(failure.status_code, 503)
            created = client.post("/api/rules", data={
                "name": "Crowd", "instruction": "more than 5 people", "actions": "alarm", "cooldown": "0",
            })
            self.assertEqual(created.status_code, 200, created.text)
            rule_id = created.json()["id"]
            self.assertEqual(client.get("/api/rules").json()[0]["name"], "Crowd")
            self.assertEqual(client.patch(f"/api/rules/{rule_id}?enabled=false").json()["enabled"], False)
            event_id = self.store.add_event(rule_id, "Crowd", "Crowd detected", None, ["alarm"])
            self.assertEqual(client.get("/api/events").json()[0]["id"], event_id)
            self.assertEqual(client.delete(f"/api/events/{event_id}").status_code, 200)
            self.assertEqual(client.delete(f"/api/rules/{rule_id}").status_code, 200)
            self.assertEqual(client.get("/api/rules").json(), [])

    def test_real_pipeline_joins_postgres_frames_in_capture_order(self):
        async def exercise(folder):
            settings = Settings(_env_file=None, data_dir=folder, object_tiles_enabled=False,
                                rule_confirmations=1, monitor_analysis_workers=2)
            source = SimpleNamespace(status=lambda: {"connected": False, "generation": 1})
            detector = SimpleNamespace(enabled=True, error=None, supports=lambda labels: True,
                                       detect_sample=AsyncMock(return_value=({"person": 7}, [])))
            first_started, release_first = asyncio.Event(), asyncio.Event()
            first_frame = np.zeros((64, 64, 3), np.uint8)
            first_image = base64.b64encode(encode_jpeg(first_frame)).decode()

            async def chat(messages, schema):
                # Workers run in parallel, so block by frame content rather than by call order.
                if first_image in messages[1]["images"]:
                    first_started.set()
                    await release_first.wait()
                return json.dumps({"people_count": 7, "summary": "Visible group",
                                   "rules": [{"id": 1, "triggered": True,
                                              "evidence": "Four people", "observed_count": 4}]})

            ollama = SimpleNamespace(model="test", model_version="test", chat=chat)
            names = ("list_rules", "get_rule", "enqueue_frame_analysis", "frames_needing_dispatch",
                     "prepare_frame_batch", "unfinished_frame_jobs", "frame_component_results",
                     "claim_frame_component", "finish_frame_component", "complete_frame_analysis",
                     "load_frame_rule_state", "save_frame_rule_state", "frame_event", "latest_rule_event",
                     "add_event", "get_event", "set_event_results")
            with ExitStack() as stack:
                for name in names:
                    stack.enter_context(patch.object(db, name, getattr(self.store, name)))
                stack.enter_context(patch("app.monitor.get_settings", return_value=settings))
                monitor = Monitor(source, ollama, asyncio.Semaphore(2), SimpleNamespace(broadcast=AsyncMock()),
                                  detector, SimpleNamespace(), SimpleNamespace())
                rule = self.store.add_rule("Group", "at least 3 males", ["alarm"], None, 0)
                first = self.queue.enqueue_frame_analysis(1, time.time() - 3, 0, "file", "test",
                                                           encode_jpeg(first_frame), source_key="source")
                second = self.queue.enqueue_frame_analysis(1, time.time() - 2, 1, "file", "test",
                                                            encode_jpeg(np.full((64, 64, 3), 255, np.uint8)),
                                                            source_key="source")
                task = asyncio.create_task(monitor.pipeline.run())
                try:
                    async with asyncio.timeout(10):
                        await first_started.wait()
                        while self.queue.frame_component_results(second).get("ollama", {}).get("state") != "completed":
                            await asyncio.sleep(0.02)
                        self.assertEqual(self.store.list_events(), [])
                        release_first.set()
                        while self.queue.frame_analysis_queue_status()["completed"] != 2:
                            await asyncio.sleep(0.02)
                    self.assertEqual([event["frame_job_id"] for event in self.store.list_events()], [second, first])
                    self.assertEqual(self.store.list_events()[0]["rule_id"], rule["id"])
                finally:
                    release_first.set()
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    await monitor.close()

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "snapshots").mkdir()
            asyncio.run(exercise(folder))
