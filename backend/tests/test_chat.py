import asyncio
import base64
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import cv2
import httpx
import numpy as np

from app.chat_frames import ChatContextError, EvidenceCache, FrameSelectionError, build_evidence
from app.config import Settings
from app.ollama_client import OllamaError
from app.video import VideoSource
from tests.pg_support import PostgresFixture, requires_postgres
from core.auth import Principal, UserRole


def publish(source, value, position):
    source._publish(threading.Event(), np.full((64, 96, 3), value, np.uint8), position)


def decode_frame(frame):
    jpeg = base64.b64decode(frame["image"].split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def frame_answer(**changes):
    answer = {"observation": "People are standing in a dim outdoor area."}
    answer.update(changes)
    return json.dumps(answer)


class ChatFrameTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "timed.avi"
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
        self.assertTrue(writer.isOpened(), "Cannot create the test video")
        for i in range(40):
            writer.write(np.full((64, 96, 3), i * 5, np.uint8))
        writer.release()
        self.source = VideoSource()
        self.source.kind = "file"
        self.source.path = str(self.path)
        self.source.label = "timed.avi"
        self.source.connected = True
        publish(self.source, 25, 0.5)

    def evidence(self, question):
        return build_evidence(self.source.chat_snapshot(), question, 768, 90)

    def test_current_frame_and_metadata_are_frozen_together(self):
        snapshot = self.source.chat_snapshot()
        publish(self.source, 200, 3.0)
        self.source.label = "a different source"
        evidence = build_evidence(snapshot, "How many people?", 768, 90)
        self.assertEqual(evidence["scope"], "current")
        self.assertEqual(evidence["source"], "timed.avi")
        self.assertEqual(len(evidence["frames"]), 1)
        frame = evidence["frames"][0]
        self.assertEqual(frame["video_seconds"], 0.5)
        self.assertGreater(frame["captured_at"], 0)
        self.assertAlmostEqual(float(decode_frame(frame).mean()), 25, delta=2)

    def test_explicit_timestamp_uses_the_requested_video_frame(self):
        for text in ("How many at 00:02?", "What is visible at 2 seconds?"):
            with self.subTest(text=text):
                evidence = self.evidence(text)
                self.assertEqual(evidence["scope"], "timestamp")
                frame = evidence["frames"][0]
                self.assertAlmostEqual(frame["video_seconds"], 2, delta=0.1)
                self.assertAlmostEqual(float(decode_frame(frame).mean()), 100, delta=3)

    def test_range_and_whole_video_are_bounded_chronological_samples(self):
        for question, scope in (("between 00:01 and 00:03", "range"),
                                ("Summarize the entire video", "whole_video")):
            with self.subTest(scope=scope):
                evidence = self.evidence(question)
                times = [f["video_seconds"] for f in evidence["frames"]]
                self.assertEqual(evidence["scope"], scope)
                self.assertEqual(len(times), 6)
                self.assertEqual(times, sorted(times))
                self.assertIn("do not add", evidence["note"])
        times = [f["video_seconds"] for f in self.evidence("from 1s to 3s")["frames"]]
        self.assertAlmostEqual(times[0], 1, delta=0.1)
        self.assertAlmostEqual(times[-1], 3, delta=0.1)

    def test_bad_time_requests_do_not_silently_analyze_current_frame(self):
        for question in ("at 00:90", "at 00:10", "between 00:03 and 00:01", "at 4 seconds",
                         "at -1s", "at 00:01:2", "at 2:bad"):
            with self.subTest(question=question), self.assertRaises(FrameSelectionError):
                self.evidence(question)
        self.source.kind = "stream"
        with self.assertRaisesRegex(FrameSelectionError, "require an uploaded video"):
            self.evidence("at 00:02")
        self.source.kind = "file"
        self.source.path = str(self.path.with_name("missing.avi"))
        with self.assertRaisesRegex(FrameSelectionError, "no longer available"):
            self.evidence("at 00:02")

    def test_live_frame_shows_capture_time_not_a_video_position(self):
        self.source.kind = "stream"
        evidence = self.evidence("How many people?")
        frame = evidence["frames"][0]
        self.assertIsNone(frame["video_seconds"])
        self.assertIn("Captured", frame["label"])
        self.assertGreater(frame["captured_at"], 0)
        self.source.connected = False
        self.assertIsNone(self.source.chat_snapshot())


class EvidenceCacheTests(unittest.TestCase):
    def test_expired_evicted_or_other_source_evidence_is_never_silently_replaced(self):
        cache = EvidenceCache(max_bytes=350, ttl=30)
        with patch("app.chat_frames.time.monotonic", return_value=100):
            first = cache.remember({"source_generation": 1, "frames": [], "note": "a" * 100})
            second = cache.remember({"source_generation": 1, "frames": [], "note": "b" * 100})
            with self.assertRaisesRegex(ChatContextError, "expired"):
                cache.recall(first["context_id"], 1)
            self.assertEqual(cache.recall(second["context_id"], 1)["frames"], [])
            with self.assertRaisesRegex(ChatContextError, "source changed"):
                cache.recall(second["context_id"], 2)
        with patch("app.chat_frames.time.monotonic", return_value=130):
            with self.assertRaisesRegex(ChatContextError, "expired"):
                cache.recall(second["context_id"], 1)
        with self.assertRaisesRegex(ChatContextError, "cache limit"):
            cache.remember({"source_generation": 1, "frames": [], "note": "x" * 500})


@requires_postgres
class ChatApiTests(PostgresFixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from app import main
        self.main = main
        self.source = VideoSource()
        self.source.kind = "file"
        self.source.connected = True
        self.source.label = "original.mp4"
        publish(self.source, 35, 7.5)
        self.source_patch = patch.object(main, "source", self.source)
        self.source_patch.start()
        self.addCleanup(self.source_patch.stop)
        auth_patch = patch.object(main, "authenticator", Mock(
            authenticate=Mock(return_value=Principal("test-admin", UserRole.ADMIN)),
        ))
        auth_patch.start()
        self.addCleanup(auth_patch.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test",
            headers={"Authorization": "Bearer test"},
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_chat_defaults_to_fast_and_detailed_uses_slow_profile(self):
        fast_answer = AsyncMock(return_value=frame_answer())
        slow_answer = AsyncMock(return_value=frame_answer())
        with patch.object(self.main.fast_chat_ollama, "chat", fast_answer), \
                patch.object(self.main.slow_chat_ollama, "chat", slow_answer):
            fast = await self.client.post("/api/chat", json={"message": "What is happening?"})
            slow = await self.client.post("/api/chat", json={"message": "What is happening?", "mode": "slow"})
        self.assertEqual(fast.status_code, 200, fast.text)
        self.assertEqual(slow.status_code, 200, slow.text)
        fast_answer.assert_awaited_once()
        slow_answer.assert_awaited_once()
        self.assertEqual(self.main.fast_chat_ollama.model, "qwen3-vl:8b")
        self.assertEqual(self.main.slow_chat_ollama.model, "qwen3-vl:32b")
        self.assertEqual(self.main.monitor_ollama.model, self.main.settings.ollama_model)

    async def test_detailed_request_reuses_original_now_frame_after_disconnect(self):
        with patch.object(self.main.fast_chat_ollama, "chat", AsyncMock(return_value=frame_answer())), \
                patch.object(self.main.slow_chat_ollama, "chat", AsyncMock(return_value=frame_answer())) as slow:
            first = await self.client.post("/api/chat", json={"message": "What is happening now?"})
            evidence = json.loads(first.text.splitlines()[0])["evidence"]
            publish(self.source, 210, 2.33)
            detailed = await self.client.post("/api/chat", json={
                "message": "What is happening now?", "mode": "slow", "reuse_context": True,
                "context_id": evidence["context_id"]})
            self.assertEqual(detailed.status_code, 200)
            self.assertEqual(json.loads(detailed.text.splitlines()[0])["evidence"]["frames"], evidence["frames"])
            self.assertEqual(slow.call_args.args[0][-1]["images"],
                             [evidence["frames"][0]["image"].split(",", 1)[1]])
            missing = await self.client.post("/api/chat", json={"message": "now", "reuse_context": True})
            self.assertEqual(missing.status_code, 400)
            self.source.close()
            disconnected = await self.client.post("/api/chat", json={
                "message": "What is happening now?", "mode": "slow", "reuse_context": True,
                "context_id": evidence["context_id"]})
            self.assertEqual(disconnected.status_code, 200)
            self.assertEqual(json.loads(disconnected.text.splitlines()[0])["evidence"]["frames"], evidence["frames"])
            self.assertEqual(slow.await_count, 2)

    async def test_unknown_chat_mode_is_rejected_instead_of_falling_back(self):
        response = await self.client.post("/api/chat", json={"message": "What is happening?", "mode": "qwen3-vl:32b"})
        self.assertEqual(response.status_code, 422)

    async def test_exact_input_jpeg_is_returned_even_when_playback_changes_while_queued(self):
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        class Gate:
            async def __aenter__(self):
                entered.set()
                await release.wait()

            async def __aexit__(self, *args):
                pass

        async def answer(messages, schema):
            calls.append(messages)
            return frame_answer()

        with patch.object(self.main, "llm_lock", Gate()), \
                patch.object(self.main.fast_chat_ollama, "chat", answer):
            task = asyncio.create_task(self.client.post("/api/chat", json={"message": "How many males and females?"}))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                publish(self.source, 220, 40)
                self.source.label = "replacement.mp4"
            finally:
                release.set()
            response = await asyncio.wait_for(task, 5)
        self.assertEqual(response.status_code, 200)
        packets = [json.loads(line) for line in response.text.splitlines()]
        evidence = packets[0]["evidence"]
        frame = evidence["frames"][0]
        self.assertEqual(frame["video_seconds"], 7.5)
        self.assertEqual(evidence["source"], "original.mp4")
        self.assertAlmostEqual(float(decode_frame(frame).mean()), 35, delta=2)
        self.assertEqual(calls[0][-1]["images"], [frame["image"].split(",", 1)[1]])
        self.assertIn("exactly ONE", calls[0][0]["content"])
        self.assertIn("unknown", calls[0][0]["content"])
        self.assertIn("Frame 1 (7.50s in video)", packets[1]["delta"])
        self.assertEqual(packets[-1], {"done": True})

    async def test_measured_detector_counts_ground_the_prompt_and_evidence(self):
        prompts = []

        async def answer(messages, schema):
            prompts.append(messages[0]["content"])
            return frame_answer(observation="I can see about 2 people.")

        with patch.object(self.main.detector, "measure", return_value={"person": 2, "chair": 1}), \
                patch.object(self.main.fast_chat_ollama, "chat", answer):
            response = await self.client.post("/api/chat", json={"message": "How many people?"})
        packets = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(packets[0]["evidence"]["frames"][0]["detected"], {"person": 2, "chair": 1})
        self.assertIn('"person": 2, "chair": 1', prompts[0])
        self.assertIn("exact image", prompts[0])
        self.assertEqual(packets[1]["delta"], "Frame 1 (7.50s in video):\nI can see about 2 people.")

    async def test_chat_without_a_ready_detector_has_no_detector_claims(self):
        prompts = []

        async def answer(messages, schema):
            prompts.append(messages[0]["content"])
            return frame_answer()

        with patch.object(self.main.detector, "measure", return_value=None), \
                patch.object(self.main.fast_chat_ollama, "chat", answer):
            response = await self.client.post("/api/chat", json={"message": "How many people?"})
        packets = [json.loads(line) for line in response.text.splitlines()]
        self.assertIsNone(packets[0]["evidence"]["frames"][0]["detected"])
        self.assertNotIn("YOLO", prompts[0])

    async def test_model_errors_keep_evidence_and_never_look_like_success(self):
        async def failure(messages, schema):
            raise OllamaError("model unavailable")

        with patch.object(self.main.fast_chat_ollama, "chat", failure):
            response = await self.client.post("/api/chat", json={"message": "What is here?"})
        packets = [json.loads(line) for line in response.text.splitlines()]
        self.assertIn("evidence", packets[0])
        self.assertEqual(packets[-1], {"error": "model unavailable"})
        self.assertFalse(any(packet.get("done") for packet in packets))

    async def test_hallucinated_references_and_invalid_contracts_never_reach_chat(self):
        for raw in (frame_answer(observation="Frame 7 at 11.58s shows a crowd."),
                    frame_answer(observation="At 00:13 people leave."),
                    frame_answer(frame_id=7), frame_answer(observation=True),
                    frame_answer(observation="   "), "not JSON"):
            with self.subTest(raw=raw), patch.object(self.main.fast_chat_ollama, "chat", AsyncMock(return_value=raw)):
                response = await self.client.post("/api/chat", json={"message": "What is happening?"})
                packets = [json.loads(line) for line in response.text.splitlines()]
                self.assertIn("evidence", packets[0])
                self.assertIn("error", packets[-1])
                self.assertFalse(any("delta" in packet or packet.get("done") for packet in packets))

    async def test_clothing_followup_is_not_replaced_by_a_presentation_breakdown(self):
        raw = frame_answer(
            observation="The person on the left wears a dark blue denim jacket; the shirt underneath is unclear.")
        with patch.object(self.main.detector, "measure", return_value={"person": 2}), \
                patch.object(self.main.fast_chat_ollama, "chat", AsyncMock(return_value=raw)) as chat:
            response = await self.client.post("/api/chat", json={"message": "Describe the scene"})
            context_id = json.loads(response.text.splitlines()[0])["evidence"]["context_id"]
            for question in (
                "what is the color of the shirt that the male person is wearing",
                "What colour is the female person's coat?",
            ):
                with self.subTest(question=question):
                    response = await self.client.post("/api/chat", json={
                        "message": question, "context_id": context_id, "reuse_context": True,
                        "history": [{"role": "user", "content": "Describe the scene"}],
                    })
                    packets = [json.loads(line) for line in response.text.splitlines()]
                    self.assertEqual(packets[0]["evidence"]["context_id"], context_id)
                    text = packets[1]["delta"]
                    self.assertIn("dark blue denim jacket", text)
                    self.assertNotIn("Male-presenting:", text)
                    self.assertNotIn("Sex or gender identity", text)
                    request = chat.call_args.args[0][-1]
                    self.assertEqual(request["content"], question)
                    self.assertEqual(request["images"],
                                     [packets[0]["evidence"]["frames"][0]["image"].split(",", 1)[1]])

    async def test_questions_and_model_answers_are_preserved_without_keyword_routing(self):
        cases = [
            ("How many males and females?", "I cannot reliably estimate that breakdown from the visible clothing."),
            ("How many chairs and helmets?", "I can see 3 chairs and 2 helmets."),
            ("What colour shirt is the male wearing, and how many people are here?",
             "The shirt is obscured by a blue jacket, and about 2 people are visible."),
            ("Is the door open?", "The door on the left appears closed."),
        ]
        with patch.object(self.main.detector, "measure", return_value={"person": 2}):
            for question, answer in cases:
                with self.subTest(question=question), patch.object(
                        self.main.fast_chat_ollama, "chat", AsyncMock(return_value=frame_answer(observation=answer))) as model:
                    response = await self.client.post("/api/chat", json={"message": question})
                    text = json.loads(response.text.splitlines()[1])["delta"]
                    self.assertEqual(text, f"Frame 1 (7.50s in video):\n{answer}")
                    self.assertEqual(model.call_args.args[0][-1]["content"], question)
                    self.assertEqual(len(model.call_args.args[0][-1]["images"]), 1)

    async def test_invalid_references_are_corrected_without_replacing_the_model_answer(self):
        first = frame_answer(observation="Frame 7 has a crowd.")
        corrected = frame_answer(observation="There appear to be 3 chairs and 2 helmets.")
        model = AsyncMock(side_effect=[first, corrected])
        with patch.object(self.main.detector, "measure", return_value={"person": 5, "chair": 3}), \
                patch.object(self.main.fast_chat_ollama, "chat", model):
            response = await self.client.post("/api/chat", json={"message": "How many chairs and helmets?"})
        packets = [json.loads(line) for line in response.text.splitlines()]
        text = packets[1]["delta"]
        self.assertEqual(text, "Frame 1 (7.50s in video):\nThere appear to be 3 chairs and 2 helmets.")
        self.assertEqual(model.await_count, 2)
        self.assertTrue(packets[-1]["done"])

    async def test_detector_context_does_not_replace_the_model_answer(self):
        raw = frame_answer(observation="A tie is not clearly visible; I cannot confidently count ties.")
        with patch.object(self.main.detector, "labels", ("person", "tie")), \
                patch.object(self.main.detector, "measure", return_value={"person": 7}), \
                patch.object(self.main.fast_chat_ollama, "chat", AsyncMock(return_value=raw)):
            response = await self.client.post("/api/chat", json={"message": "How many ties are visible?"})
        text = json.loads(response.text.splitlines()[1])["delta"]
        self.assertEqual(text, "Frame 1 (7.50s in video):\n"
                         "A tie is not clearly visible; I cannot confidently count ties.")

    async def test_whole_video_has_exactly_one_independent_answer_per_evidence_frame(self):
        capture_calls = []
        frames = [{"id": number, "label": f"{number}.00s in video", "detected": {"person": number},
                   "image": f"data:image/jpeg;base64,image{number}"} for number in range(1, 7)]

        async def answer(messages, schema):
            capture_calls.append(messages)
            return frame_answer()

        with patch.object(self.main, "build_evidence", return_value={"frames": frames, "note": "Sampled frames."}), \
                patch.object(self.main.fast_chat_ollama, "chat", answer):
            response = await self.client.post("/api/chat", json={
                "message": "Summarize the whole video",
                "history": [{"role": "assistant", "content": "Earlier answer", "images": ["old-image"]}]})
        packets = [json.loads(line) for line in response.text.splitlines()]
        answers = [packet["delta"] for packet in packets if "delta" in packet]
        self.assertEqual(len(answers), 6)
        for number, (text, messages) in enumerate(zip(answers, capture_calls), 1):
            self.assertIn(f"Frame {number} ({number}.00s in video)", text)
            self.assertEqual(messages[-1]["images"], [f"image{number}"])
            self.assertNotIn("images", messages[1])
        self.assertEqual(packets[-1], {"done": True})

    async def test_no_frame_and_invalid_time_requests_are_explicit_errors(self):
        response = await self.client.post("/api/chat", json={"message": "How many at 00:20?"})
        self.assertEqual(response.status_code, 400)  # test source has no file backing it
        self.source.connected = False
        response = await self.client.post("/api/chat", json={"message": "How many?"})
        self.assertEqual(response.status_code, 409)

    async def test_followup_reuses_exact_evidence_and_history_after_video_advances(self):
        model = AsyncMock(return_value=frame_answer(observation="A person is holding a dark object."))
        with patch.object(self.main.fast_chat_ollama, "chat", model):
            first = await self.client.post("/api/chat", json={"message": "What is happening?"})
            evidence = json.loads(first.text.splitlines()[0])["evidence"]
            publish(self.source, 210, 2.33)
            followup = await self.client.post("/api/chat", json={
                "message": "Is that a device?", "context_id": evidence["context_id"],
                "history": [{"role": "assistant", "content": "A person is holding a dark object."}]})
        packets = [json.loads(line) for line in followup.text.splitlines()]
        self.assertEqual(packets[0]["evidence"]["frames"], evidence["frames"])
        self.assertEqual(packets[0]["evidence"]["frames"][0]["video_seconds"], 7.5)
        self.assertIn("Reusing", packets[0]["evidence"]["note"])
        self.assertEqual(model.call_args.args[0][-1]["images"],
                         [evidence["frames"][0]["image"].split(",", 1)[1]])
        self.assertIn("A person is holding", model.call_args.args[0][1]["content"])

    async def test_latest_request_overrides_prior_evidence_but_source_change_is_not_silent(self):
        with patch.object(self.main.fast_chat_ollama, "chat", AsyncMock(return_value=frame_answer())) as model:
            response = await self.client.post("/api/chat", json={"message": "What is happening?"})
            evidence = json.loads(response.text.splitlines()[0])["evidence"]
            publish(self.source, 210, 2.33)
            response = await self.client.post("/api/chat", json={
                "message": "What is happening now?", "context_id": evidence["context_id"],
                "history": [{"role": "assistant", "content": "Old scene details"}]})
            self.assertEqual(json.loads(response.text.splitlines()[0])["evidence"]["frames"][0]["video_seconds"], 2.33)
            self.assertNotIn("Old scene details", json.dumps(model.call_args.args[0]))
            self.source.close()
            response = await self.client.post("/api/chat", json={
                "message": "Is that a device?", "context_id": evidence["context_id"]})
            self.assertEqual(response.status_code, 409)
            self.assertIn("source changed", response.json()["detail"])

    async def test_explicit_timestamp_overrides_followup_but_invalid_time_does_not_fall_back(self):
        with patch.object(self.main.fast_chat_ollama, "chat", AsyncMock(return_value=frame_answer())):
            response = await self.client.post("/api/chat", json={"message": "What is happening?"})
            evidence = json.loads(response.text.splitlines()[0])["evidence"]
            response = await self.client.post("/api/chat", json={
                "message": "What about at 00:90?", "context_id": evidence["context_id"]})
            self.assertEqual(response.status_code, 400)
            with patch.object(self.main, "build_evidence", return_value={
                **evidence, "scope": "timestamp", "note": "New timestamp requested."}) as build:
                await self.client.post("/api/chat", json={
                    "message": "What about at 2 seconds?", "context_id": evidence["context_id"]})
                build.assert_called_once()

    async def test_existing_frozen_evidence_can_be_discussed_during_a_camera_outage(self):
        with patch.object(self.main.fast_chat_ollama, "chat", AsyncMock(return_value=frame_answer())):
            response = await self.client.post("/api/chat", json={"message": "What is happening?"})
            evidence = json.loads(response.text.splitlines()[0])["evidence"]
            self.source.connected = False
            response = await self.client.post("/api/chat", json={
                "message": "What is that object?", "context_id": evidence["context_id"]})
        packets = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(packets[0]["evidence"]["frames"], evidence["frames"])
        self.assertTrue(packets[-1]["done"])

    async def test_explicit_previous_frames_work_after_disconnect_but_new_frames_do_not(self):
        model = AsyncMock(return_value=frame_answer())
        with patch.object(self.main.fast_chat_ollama, "chat", model):
            first = await self.client.post("/api/chat", json={"message": "What is happening?"})
            evidence = json.loads(first.text.splitlines()[0])["evidence"]
            self.source.close()
            previous = await self.client.post("/api/chat", json={
                "message": "What is that object?", "context_id": evidence["context_id"],
                "allow_previous_source": True})
            self.assertEqual(previous.status_code, 200)
            self.assertEqual(json.loads(previous.text.splitlines()[0])["evidence"]["frames"], evidence["frames"])
            latest = await self.client.post("/api/chat", json={"message": "What is happening?"})
            self.assertEqual(latest.status_code, 409)
            now = await self.client.post("/api/chat", json={
                "message": "What is happening now?", "context_id": evidence["context_id"],
                "allow_previous_source": True})
            self.assertEqual(now.status_code, 409)
            expired = await self.client.post("/api/chat", json={
                "message": "What is that?", "context_id": "0" * 32, "allow_previous_source": True})
            self.assertEqual(expired.status_code, 409)
            self.assertEqual(model.await_count, 2)

    async def test_unknown_context_is_explicit_error_and_never_uses_a_different_frame(self):
        with patch.object(self.main.fast_chat_ollama, "chat") as model:
            response = await self.client.post("/api/chat", json={
                "message": "Is that a device?", "context_id": "0" * 32})
        self.assertEqual(response.status_code, 409)
        model.assert_not_called()

    async def test_metadata_echo_is_corrected_and_not_passed_back_as_visual_history(self):
        model = AsyncMock(side_effect=[
            frame_answer(observation="One frame frozen when the question reached the server; playback may have moved on."),
            frame_answer(observation="The held object has a short barrel and grip; it resembles a handgun.")])
        history = [{"role": "assistant", "content":
                    "One frame frozen when the question reached the server; playback may have moved on.\n\n"
                    "Frame 1 (9.08s in video):\nModel description (may be inaccurate): A person holds a device.\n"
                    "Visible people (YOLO estimate): 8."}]
        with patch.object(self.main.fast_chat_ollama, "chat", model):
            response = await self.client.post("/api/chat", json={"message": "Is that a device?", "history": history})
        packets = [json.loads(line) for line in response.text.splitlines()]
        self.assertIn("resembles a handgun", packets[1]["delta"])
        self.assertNotIn("One frame frozen", packets[1]["delta"])
        self.assertEqual(model.await_count, 2)
        self.assertNotIn("One frame frozen", model.call_args.args[0][1]["content"])


if __name__ == "__main__":
    unittest.main()
