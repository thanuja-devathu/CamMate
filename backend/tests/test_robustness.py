import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import cv2
import httpx
import numpy as np
import psycopg

from app import db
from app.config import Settings
from app.postgres_monitoring import LINK_TTL
from app.ollama_client import OllamaClient, OllamaError
from app.telegram import Telegram, TelegramError
from app.video import FRAME_STALE_AFTER, VideoSource, resize_max
from app.faces import FaceError, crop_face
from app.monitor import Hub
from core.auth import Principal, UserRole
from tests.pg_support import PostgresFixture, requires_postgres


@requires_postgres
class ApiRobustnessTests(PostgresFixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from app import main
        self.main = main
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(_env_file=None, data_dir=Path(self.tmp.name))
        for folder in ("uploads", "refs", "snapshots"):
            (self.settings.data_dir / folder).mkdir()
        self.source = VideoSource()
        for target, name, value in ((main, "settings", self.settings), (main, "source", self.source),
                                    (main, "authenticator", Mock(
                                        authenticate=Mock(return_value=Principal("test-admin", UserRole.ADMIN))
                                    ))):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app, raise_app_exceptions=False),
                                        base_url="http://test", headers={"Authorization": "Bearer test"})
        self.addAsyncCleanup(self.client.aclose)

    async def test_empty_or_invalid_reference_is_client_error(self):
        for path in ("/api/rules/reference-check", "/api/rules"):
            for content in (b"", b"not an image"):
                with self.subTest(path=path, content=content):
                    r = await self.client.post(path, files={"image": ("empty.jpg", content, "image/jpeg")})
                    self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(db.list_rules(), [])

    async def test_corrupt_upload_preserves_existing_source_and_cleans_file(self):
        self.source.kind, self.source.label = "stream", "existing camera"
        with patch.object(self.source, "open") as op:
            for content in (b"", b"not a video"):
                r = await self.client.post("/api/source/upload", files={"file": ("bad.mp4", content, "video/mp4")})
                self.assertEqual(r.status_code, 400, r.text)
            op.assert_not_called()
        self.assertEqual(self.source.label, "existing camera")
        self.assertEqual(list((self.settings.data_dir / "uploads").iterdir()), [])

    async def test_stalled_stream_ends_when_the_browser_disconnects(self):
        frame = np.zeros((8, 8, 3), np.uint8)
        self.source.kind, self.source.label = "stream", "cam"
        self.source.connected, self.source._frame, self.source._frame_id = True, frame, 1
        self.source._frame_time = time.time()
        disconnected = asyncio.Event()

        class Req:
            headers = {"authorization": "Bearer test"}

            async def is_disconnected(self):
                return disconnected.is_set()

        response = await self.main.stream(Req(), boxes=False)
        chunks = response.body_iterator
        self.assertIn(b"image/jpeg", await asyncio.wait_for(anext(chunks), 3))
        asyncio.get_running_loop().call_later(0.2, disconnected.set)
        with self.assertRaises(StopAsyncIteration):
            await asyncio.wait_for(anext(chunks), 3)

    async def test_analysis_frame_endpoint_returns_only_the_current_frame(self):
        with patch.object(self.main, "monitor") as monitor:
            monitor.processing_frame_jpeg.side_effect = lambda frame_id: b"jpeg data" if frame_id == 12 else None
            response = await self.client.get("/api/monitor/frame/12")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, b"jpeg data")
            self.assertEqual(response.headers["content-type"], "image/jpeg")
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual((await self.client.get("/api/monitor/frame/11")).status_code, 404)
            monitor.processing_frame_jpeg.side_effect = None
            monitor.processing_frame_jpeg.return_value = None
            self.assertEqual((await self.client.get("/api/monitor/frame/12")).status_code, 404)

    async def test_oversized_chat_and_trigger_messages_are_rejected(self):
        for path, body in (("/api/chat", {"message": "x" * 2001}), ("/api/trigger", {"message": "x" * 501})):
            r = await self.client.post(path, json=body)
            self.assertEqual(r.status_code, 422, path)

    async def test_duplicate_actions_do_not_cause_duplicate_delivery(self):
        r = await self.client.post("/api/rules", data={"instruction": "more than 2 cars", "actions": "alarm,alarm"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["actions"], ["alarm"])

    async def test_ambiguous_count_rules_are_rejected_with_an_actionable_explanation(self):
        instruction = "more than 3 women and no men"
        preview = await self.client.get("/api/rules/preview", params={"instruction": instruction})
        self.assertFalse(preview.json()["supported"])
        response = await self.client.post("/api/rules", data={"instruction": instruction})
        self.assertEqual(response.status_code, 400)
        self.assertIn("one unambiguous count", response.json()["detail"])
        self.assertEqual(db.list_rules(), [])

    async def test_edit_preserves_identity_pause_state_recipients_and_alert_history(self):
        original = db.add_rule("Custom name", "more than 5 people", ["alarm", "telegram", "ntfy"],
                               None, 120, "private-chat", "Owner", "private-topic")
        db.set_rule_enabled(original["id"], False)
        event_id = db.add_event(original["id"], original["name"], "Historical alert", None, ["alarm"])
        version = self.main.monitor._rule_versions.get(original["id"], 0)
        response = await self.client.put(f"/api/rules/{original['id']}", data={
            "instruction": "more than 8 people", "actions": "alarm,telegram,ntfy", "cooldown": "0"})
        self.assertEqual(response.status_code, 200, response.text)
        edited = response.json()
        stored = db.get_rule(original["id"])
        self.assertEqual((edited["id"], edited["name"], edited["cooldown"], edited["enabled"]),
                         (original["id"], "Custom name", 0, False))
        self.assertEqual(edited["created_at"], original["created_at"])
        self.assertEqual(stored["telegram_chat_id"], "private-chat")
        self.assertEqual(stored["ntfy_topic"], "private-topic")
        self.assertNotIn("telegram_chat_id", edited)
        self.assertNotIn("ntfy_topic", edited)
        self.assertEqual(db.get_event(event_id)["message"], "Historical alert")
        self.assertGreater(self.main.monitor._rule_versions[original["id"]], version)
        self.assertEqual(len(db.list_rules()), 1)

    async def test_invalid_or_missing_rule_edit_is_atomic(self):
        original = db.add_rule("more than 5 people", "more than 5 people", ["alarm"], None, 120)
        for changes, expected in [
            ({"instruction": ""}, 400), ({"instruction": "a person enters"}, 400),
            ({"instruction": "more than 3 people", "actions": "invalid"}, 400),
            ({"instruction": "more than 3 people", "actions": "telegram"}, 400),
            ({"instruction": "more than 3 people", "cooldown": "-1"}, 422),
        ]:
            response = await self.client.put(f"/api/rules/{original['id']}", data=changes)
            self.assertEqual(response.status_code, expected, response.text)
            self.assertEqual(db.get_rule(original["id"]), original)
        response = await self.client.put("/api/rules/99999", data={"instruction": "more than 3 people"})
        self.assertEqual(response.status_code, 404)

    async def test_edit_keeps_replaces_and_removes_reference_without_losing_old_alert_image(self):
        _, jpeg = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))
        original_path = self.settings.data_dir / "refs" / "old.jpg"
        original_path.write_bytes(jpeg.tobytes())
        original = db.add_rule("Reference", "the same object is visible", ["alarm"], "old.jpg", 120, ref_kind="object")
        endpoint = f"/api/rules/{original['id']}"
        response = await self.client.put(endpoint, data={"instruction": "the same object is visible", "cooldown": "30"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["ref_image"], "old.jpg")
        with patch.object(self.main.faces, "classify_reference", return_value={"kind": "object"}):
            response = await self.client.put(endpoint, data={"instruction": "the same object is visible"},
                                             files={"image": ("new.jpg", jpeg.tobytes(), "image/jpeg")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotEqual(response.json()["ref_image"], "old.jpg")
        self.assertTrue(original_path.exists())
        self.assertTrue((self.settings.data_dir / "refs" / response.json()["ref_image"]).exists())
        response = await self.client.put(endpoint, data={
            "instruction": "more than 4 people", "remove_image": "true", "actions": "alarm"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["ref_image"])
        self.assertIsNone(response.json()["ref_kind"])

    async def test_edit_existing_face_reference_enforces_face_only_conditions(self):
        original = db.add_rule("Face", "this person is visible", ["alarm"], "face.jpg", 120, ref_kind="face")
        response = await self.client.put(f"/api/rules/{original['id']}",
                                         data={"instruction": "this person holding a bag"})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(db.get_rule(original["id"]), original)

    async def test_database_failure_during_edit_removes_only_new_reference(self):
        _, jpeg = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))
        original = db.add_rule("Original", "the same object is visible", ["alarm"], "old.jpg", 120, ref_kind="object")
        original_path = self.settings.data_dir / "refs" / "old.jpg"
        original_path.write_bytes(jpeg.tobytes())
        with patch.object(self.main.faces, "classify_reference", return_value={"kind": "object"}), \
                patch.object(db, "update_rule", side_effect=psycopg.OperationalError("database is locked")):
            response = await self.client.put(f"/api/rules/{original['id']}",
                                             data={"instruction": "the same object is visible"},
                                             files={"image": ("new.jpg", jpeg.tobytes(), "image/jpeg")})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(db.get_rule(original["id"]), original)
        self.assertEqual([reference.name for reference in original_path.parent.iterdir()], ["old.jpg"])

    async def test_last_day_count_uses_entire_database_not_the_last_fifty_events(self):
        for _ in range(65):
            db.add_event(None, "test", "test", None, [])
        r = await self.client.get("/api/status")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["event_stats"]["last24h"], 65)
        self.assertEqual(len(db.list_events(50)), 50)

    async def test_delete_single_alert_preserves_other_alerts_and_rule_and_broadcasts(self):
        rule = db.add_rule("Count", "more than 5 people", ["alarm"], None, 120)
        first = db.add_event(rule["id"], "Count", "First alert", None, ["alarm"])
        second = db.add_event(rule["id"], "Count", "Second alert", None, ["alarm"])
        with patch.object(self.main.hub, "broadcast", AsyncMock()) as broadcast:
            response = await self.client.delete(f"/api/events/{first}")
            self.assertEqual(response.status_code, 200, response.text)
            broadcast.assert_awaited_once_with({"type": "event_deleted", "event_id": first})
            response = await self.client.delete(f"/api/events/{first}")
            self.assertEqual(response.status_code, 404)
            self.assertEqual(broadcast.await_count, 1)
        self.assertIsNone(db.get_event(first))
        self.assertIsNotNone(db.get_event(second))
        self.assertEqual(db.get_rule(rule["id"]), rule)
        self.assertEqual(db.event_stats()["total"], 1)
        db.set_event_results(first, {"alarm": "completed after deletion"})
        self.assertIsNone(db.get_event(first))

    async def test_alerts_at_the_same_clock_tick_have_distinct_snapshots(self):
        with patch.object(self.main.monitor, "s", self.settings), \
                patch("app.monitor.time.time", return_value=1000), \
                patch.object(self.main.hub, "broadcast", AsyncMock()):
            a = await self.main.monitor.fire(None, "a", "a", [], np.zeros((24, 24, 3), np.uint8))
            b = await self.main.monitor.fire(None, "b", "b", [], np.full((24, 24, 3), 255, np.uint8))
            await asyncio.gather(*self.main.monitor._tasks)
        self.assertNotEqual(a["snapshot"], b["snapshot"])
        self.assertEqual(len(list((self.settings.data_dir / "snapshots").glob("event_*.jpg"))), 2)

    async def test_disconnect_pauses_only_matching_recipient_rules(self):
        db.create_link("my-code")
        self.assertTrue(db.pair_link("my-code", "my-chat", "Me"))
        db.create_ntfy_link("push-code", "my-topic")
        mine = db.add_rule("mine", "a person", ["telegram"], None, 120, "my-chat")
        push = db.add_rule("push", "a person", ["ntfy"], None, 120, ntfy_topic="my-topic")
        other = db.add_rule("other", "a person", ["telegram"], None, 120, "other-chat")
        r = await self.client.delete("/api/telegram/pair/my-code")
        self.assertEqual(r.status_code, 200)
        self.assertFalse(db.get_rule(mine["id"])["enabled"])
        self.assertTrue(db.get_rule(other["id"])["enabled"])
        self.assertTrue(db.get_rule(push["id"])["enabled"])
        await self.client.delete("/api/ntfy/push-code")
        self.assertFalse(db.get_rule(push["id"])["enabled"])

    async def test_expired_pending_telegram_pairing_is_no_longer_known(self):
        with patch("app.postgres_monitoring.time.time", return_value=time.time() - LINK_TTL - 1):
            db.create_link("expired")
        r = await self.client.get("/api/telegram/pair/expired")
        self.assertEqual(r.json(), {"known": False, "paired": False, "name": None})

    async def test_face_rules_reject_additional_conditions_and_accept_presence(self):
        _, jpg = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))
        with patch.object(self.main.faces, "classify_reference", return_value={"kind": "face"}):
            for instruction, code in (("this person holding a knife", 400),
                                      ("this person is not visible", 400),
                                      ("alert me when this person is visible", 200)):
                r = await self.client.post("/api/rules", data={"instruction": instruction},
                                           files={"image": ("face.jpg", jpg.tobytes(), "image/jpeg")})
                self.assertEqual(r.status_code, code, r.text)
        self.assertEqual(len(db.list_rules()), 1)
        self.assertEqual(len(list((self.settings.data_dir / "refs").iterdir())), 1)

    async def test_video_chat_rule_alert_and_disconnect_flow(self):
        sample = self.settings.data_dir / "test.mp4"
        writer = cv2.VideoWriter(str(sample), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(10):
                writer.write(np.full((48, 64, 3), 127, np.uint8))
        finally:
            writer.release()
        self.addAsyncCleanup(asyncio.to_thread, self.source.close)
        r = await self.client.post("/api/source/upload",
                                   files={"file": ("sample.mp4", sample.read_bytes(), "video/mp4")})
        self.assertEqual(r.status_code, 200, r.text)
        for _ in range(100):
            if self.source.chat_snapshot() is not None:
                break
            await asyncio.sleep(0.01)
        self.assertIsNotNone(self.source.chat_snapshot())
        self.assertEqual(self.source.status()["width"], 64)
        self.assertEqual(len(list((self.settings.data_dir / "uploads").iterdir())), 1)
        captured = []

        async def answer(messages, schema):
            captured.extend(messages[-1]["images"])
            return json.dumps({"observation": "The scene is unclear."})

        with patch.object(self.main.fast_chat_ollama, "chat", side_effect=answer):
            r = await self.client.post("/api/chat", json={"message": "What is happening?"})
        chunks = [json.loads(line) for line in r.text.splitlines()]
        self.assertEqual(captured, [f["image"].split(",", 1)[1] for f in chunks[0]["evidence"]["frames"]])
        self.assertTrue(chunks[-1]["done"])
        r = await self.client.post("/api/rules", data={"instruction": "more than 2 cars"})
        self.assertEqual(r.status_code, 200, r.text)
        rid = r.json()["id"]
        r = await self.client.patch(f"/api/rules/{rid}?enabled=false")
        self.assertFalse(r.json()["enabled"])
        r = await self.client.patch(f"/api/rules/{rid}?enabled=true")
        self.assertTrue(r.json()["enabled"])
        with patch.object(self.main.monitor, "s", self.settings):
            r = await self.client.post("/api/trigger", json={"message": "integration test"})
            self.assertEqual(r.status_code, 200, r.text)
            event = r.json()
            await self.main.monitor.close()
        self.assertTrue((self.settings.data_dir / "snapshots" / event["snapshot"]).exists())
        self.assertIn("alarm", db.get_event(event["id"])["results"])
        r = await self.client.delete(f"/api/rules/{rid}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(db.list_rules(), [])
        await self.client.delete("/api/events")
        self.assertEqual(db.list_events(), [])
        await self.client.delete("/api/source")
        self.assertFalse(self.source.status()["active"])
        self.assertEqual(list((self.settings.data_dir / "uploads").iterdir()), [])


class VideoFailureTests(unittest.TestCase):
    def test_file_playback_rate_slows_video_without_affecting_frame_identity(self):
        source = VideoSource(playback_rate=0.25)
        source.kind = "file"
        capture = Mock()
        capture.get.return_value = 25.0
        capture.read.side_effect = [(True, np.zeros((2, 2, 3), np.uint8)), (False, None)]
        stop = Mock()
        stop.is_set.return_value = False
        with patch("app.video.time.monotonic", return_value=0.0), patch.object(source, "_publish") as publish:
            source._consume_capture(stop, "file", capture)
        stop.wait.assert_called_once_with(0.16)
        publish.assert_called_once()
        self.assertTrue(source.status()["completed"])

    def test_file_stops_at_eof_and_reports_completion(self):
        source = VideoSource()
        source.kind = "file"
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 120.0
        capture.read.side_effect = [(True, np.zeros((2, 2, 3), np.uint8)), (False, None)]
        with patch.object(source, "_open_capture", return_value=capture):
            source._run(source._stop, "file", "clip")
        status = source.status()
        self.assertTrue(status["completed"])
        self.assertFalse(status["connected"])
        self.assertIsNone(status["error"])
        capture.set.assert_not_called()
        capture.release.assert_called_once()

    def test_file_loop_changes_connection_identity_before_next_frame(self):
        source = VideoSource(end_behavior="loop")
        source.kind = "file"
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 120.0
        frame = np.zeros((2, 2, 3), np.uint8)
        capture.read.side_effect = [(True, frame), (False, None), (True, frame)]
        capture.set.return_value = True
        generations = []
        publish = source._publish

        def capture_publish(*args):
            generations.append(source.status()["connection_generation"])
            publish(*args)
            if len(generations) == 2:
                source._stop.set()

        with patch.object(source, "_open_capture", return_value=capture), \
                patch.object(source, "_publish", side_effect=capture_publish):
            source._run(source._stop, "file", "clip")
        self.assertEqual(generations, [1, 2])
        self.assertFalse(source.status()["completed"])
        capture.release.assert_called_once()

    def test_unreadable_file_reports_error_not_completion(self):
        source = VideoSource()
        source.kind = "file"
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 25.0
        capture.read.return_value = (False, None)
        with patch.object(source, "_open_capture", return_value=capture):
            source._run(source._stop, "file", "clip")
        self.assertFalse(source.status()["completed"])
        self.assertIn("no readable frames", source.status()["error"])

    def test_file_dimensions_are_known_as_soon_as_the_source_connects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
            for _ in range(5):
                writer.write(np.zeros((64, 96, 3), np.uint8))
            writer.release()
            source, stop, cap = VideoSource(), threading.Event(), cv2.VideoCapture(str(path))
            self.addCleanup(cap.release)
            source.kind = "file"
            with patch.object(source, "_publish", side_effect=lambda *a: stop.set()):
                source._consume_capture(stop, "file", cap)
            self.assertEqual((source.width, source.height), (96, 64))

    def test_stalled_frame_is_not_used_for_chat_or_analysis(self):
        source = VideoSource()
        source.kind, source.connected = "stream", True
        source._frame = np.zeros((10, 10, 3), np.uint8)
        source._frame_time = time.time() - FRAME_STALE_AFTER - 1
        self.assertFalse(source.status()["connected"])
        self.assertIsNone(source.latest()[1])
        self.assertIsNone(source.chat_snapshot())
        self.assertIn("fresh", source.status()["error"])

    def test_capture_is_released_and_error_exposed_after_decoder_exception(self):
        source = VideoSource()
        capture = Mock()
        capture.get.return_value = 25.0
        capture.read.side_effect = cv2.error("decoder failed")
        with patch.object(source, "_open_capture", return_value=capture):
            source._run(source._stop, "file", "test.mp4")
        capture.release.assert_called_once()
        self.assertFalse(source.status()["connected"])
        self.assertIn("Video capture failed", source.status()["error"])

    def test_skinny_frames_and_outside_face_crop(self):
        self.assertEqual(resize_max(np.zeros((4000, 1, 3), np.uint8), 768).shape, (768, 1, 3))
        with self.assertRaises(FaceError):
            crop_face(np.zeros((32, 32, 3), np.uint8), (100, 100, 10, 10))


class ConfigurationTests(unittest.TestCase):
    def test_invalid_rates_thresholds_and_ports_are_rejected(self):
        for values in ({"face_fps": 0}, {"yolo_fps": float("nan")}, {"port": 70000},
                       {"jpeg_quality": 101}, {"face_possible_threshold": 0.8, "face_match_threshold": 0.6}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Settings(_env_file=None, **values)


class EventFanoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_stalled_browser_does_not_block_healthy_clients(self):
        hub = Hub()
        async def stall(_):
            await asyncio.sleep(10)

        stalled = Mock(accept=AsyncMock(), send_text=AsyncMock(side_effect=stall))
        healthy = Mock(accept=AsyncMock(), send_text=AsyncMock())
        auth = Mock(authenticate=Mock(return_value=Principal("admin", UserRole.ADMIN)))
        await hub.add(stalled, auth, "token")
        await hub.add(healthy, auth, "token")
        started = time.monotonic()
        await asyncio.wait_for(hub.broadcast({"type": "event"}), 3)
        self.assertLess(time.monotonic() - started, 3)
        healthy.send_text.assert_awaited_once()
        self.assertNotIn(stalled, hub.clients)
        self.assertIn(healthy, hub.clients)


class OllamaResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_qwen_schema_uses_final_json_prompt_without_mutating_history(self):
        client = await self.client_for(b'{"message":{"content":"{\\"answer\\":\\"ok\\"}"}}')
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        for model in ("qwen3-vl:32b", "qwen3-vl:8b"):
            client.model = model
            for messages in ([{"role": "system", "content": "Analyse the image."},
                              {"role": "user", "content": "What is here?", "images": ["jpeg"]}],
                             [{"role": "user", "content": "What is here?", "images": ["jpeg"]}]):
                with self.subTest(model=model, messages=messages):
                    original = json.dumps(messages)
                    payload = client._payload(messages, False, schema)
                    self.assertNotIn("format", payload)
                    self.assertIn(json.dumps(schema), payload["messages"][0]["content"])
                    self.assertEqual(payload["messages"][-2]["images"], ["jpeg"])
                    self.assertEqual(payload["messages"][-1],
                                     {"role": "assistant", "content": "<think>\n\n</think>\n\n{"})
                    self.assertEqual(json.dumps(messages), original)
                    if messages[0]["role"] == "system":
                        self.assertTrue(payload["messages"][0]["content"].startswith("Analyse the image."))
                    self.assertEqual(json.loads(await client.chat(messages, schema)), {"answer": "ok"})

    async def test_other_models_keep_native_schema_and_qwen_plain_requests_stay_unchanged(self):
        client = await self.client_for(b'{"message":{"content":"answer"}}')
        schema = {"type": "object"}
        messages = [{"role": "user", "content": "Hello"}]
        client.model = "gemma3:latest"
        self.assertEqual(client._payload(messages, False, schema)["format"], schema)
        client.model = "qwen3-vl:32b"
        payload = client._payload(messages, True, None)
        self.assertNotIn("format", payload)
        self.assertEqual(payload["messages"], messages + [{"role": "assistant", "content": "<think>\n\n</think>\n\n"}])

    def test_scene_verdict_treats_null_weapon_fields_as_unknown(self):
        from app.model_contracts import SceneVerdict
        verdict = SceneVerdict.model_validate({
            "people_count": 2, "summary": "Two people.", "rules": [], "weapon_type": None,
            "frame_quality": None, "weapon_evidence": None, "weapon_uncertainty": None})
        self.assertEqual((verdict.weapon_type, verdict.frame_quality, verdict.weapon_evidence), ("unknown", "uncertain", ""))

    async def test_qwen_schema_answer_continues_from_prefilled_brace(self):
        client = await self.client_for(b'{"message":{"content":"\\"answer\\":\\"ok\\"}"}}')
        client.model = "qwen3-vl:8b"
        self.assertEqual(json.loads(await client.chat([{"role": "user", "content": "Hi"}], {"type": "object"})),
                         {"answer": "ok"})

    async def test_vision_requests_share_weapon_runner_options(self):
        client = await self.client_for(b'{"message":{"content":"answer"}}')
        options = client._payload([], False, None)["options"]
        self.assertEqual(options["num_ctx"], client.s.v2_weapon_vlm_context)
        self.assertEqual(options["num_thread"], client.s.v2_weapon_vlm_threads)
        text = OllamaClient(model="qwen3:8b", require_vision=False, generation_options={"num_ctx": 4096})
        self.assertEqual(text._payload([], False, None)["options"], {"temperature": 0.1, "num_ctx": 4096})
        await text.aclose()

    async def test_qwen_thinking_is_never_used_as_final_answer(self):
        client = await self.client_for(b'{"message":{"content":"","thinking":"{\\"answer\\":\\"ok\\"}"}}')
        client.model = "qwen3-vl:32b"
        with self.assertRaisesRegex(OllamaError, "no valid answer text"):
            await client.chat([], {"type": "object"})

    async def client_for(self, content):
        with patch("app.ollama_client.get_settings", return_value=Settings(_env_file=None)):
            client = OllamaClient()
        await client._client.aclose()
        client._vision_checked_at = time.monotonic()
        client._client = httpx.AsyncClient(base_url="http://model",
                                           transport=httpx.MockTransport(lambda req: httpx.Response(200, content=content)))
        self.addAsyncCleanup(client.aclose)
        return client

    async def test_bad_nonstream_response_raises_explicit_model_error(self):
        for content in (b"not JSON", b"[]", b'{"error":"inference failed"}',
                        b'{"message":{"content":null}}', b'{"message":{"content":""}}'):
            with self.subTest(content=content):
                client = await self.client_for(content)
                with self.assertRaises(OllamaError):
                    await client.chat([])

    async def test_read_timeout_explains_that_the_model_may_be_slow(self):
        client = await self.client_for(b"")
        await client._client.aclose()
        def timeout(request):
            raise httpx.ReadTimeout("", request=request)
        client._client = httpx.AsyncClient(base_url="http://model", transport=httpx.MockTransport(timeout))
        with self.assertRaisesRegex(OllamaError, "did not respond for 180 seconds"):
            await client.chat([])
        with self.assertRaisesRegex(OllamaError, "did not respond for 180 seconds"):
            _ = [token async for token in client.chat_stream([])]

    async def test_bad_or_truncated_stream_never_reports_completion(self):
        for content in (b'{"message":{"content":"partial"}}\n', b'not JSON\n', b'[]\n',
                        b'{"message":{"content":5}}\n', b'{"done":true}\n'):
            with self.subTest(content=content):
                client = await self.client_for(content)
                with self.assertRaises(OllamaError):
                    _ = [token async for token in client.chat_stream([])]

    async def test_valid_stream_and_nonstream_still_work(self):
        client = await self.client_for(b'{"message":{"content":"a"}}\n{"done":true}\n')
        self.assertEqual([t async for t in client.chat_stream([])], ["a"])
        client = await self.client_for(b'{"message":{"content":"answer"}}')
        self.assertEqual(await client.chat([]), "answer")


class TelegramResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_provider_reply_is_a_delivery_error_not_uncaught_exception(self):
        with patch("app.telegram.get_settings", return_value=Settings(_env_file=None, telegram_bot_token="test-token")):
            telegram = Telegram()
        await telegram._client.aclose()
        self.addAsyncCleanup(telegram.stop)
        for body in ([], {"ok": True}, {"ok": True, "result": None}):
            await telegram._client.aclose()
            telegram._client = httpx.AsyncClient(transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json=body)))
            with self.subTest(body=body), self.assertRaises(TelegramError):
                await telegram.send("private-chat", "test")


if __name__ == "__main__":
    unittest.main()
