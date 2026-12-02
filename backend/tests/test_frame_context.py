import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

from services.history.frame_context import FrameContextAnswer, FrameContextRunner, ollama_schema


class FrameContextRunnerTests(unittest.IsolatedAsyncioTestCase):
    def test_schema_sent_to_ollama_has_no_length_cap_but_replies_are_still_limited(self):
        # Ollama's grammar compiler rejects maxLength: 4000 ("failed to parse grammar").
        self.assertNotIn("maxLength", ollama_schema()["properties"]["context"])
        self.assertEqual(ollama_schema()["required"], ["context"])
        with self.assertRaises(ValueError):
            FrameContextAnswer.model_validate_json(json.dumps({"context": "x" * 4001}))

    async def test_summary_is_scoped_to_source_and_reports_backlog(self):
        source = Mock()
        source.status.return_value = {"generation": 4}
        ollama = Mock()
        ollama.chat = AsyncMock(return_value='{"context":"A person is visible in the completed samples."}')
        records = [{
            "id": 8,
            "source_generation": 4,
            "captured_at": 100.0,
            "position": None,
            "kind": "stream",
            "label": "camera",
            "result": {
                "status": "partial",
                "summary": "A person is standing near a doorway.",
                "people_count": 1,
                "rules": [{"id": 2, "triggered": None, "evidence": "partially occluded"}],
                "errors": ["reference check unavailable"],
            },
            "last_error": None,
        }]
        with patch("services.history.frame_context.db.recent_frame_analyses", return_value=records), \
                patch("services.history.frame_context.db.frame_analysis_queue_status",
                      return_value={"pending": 3, "processing": 1, "oldest_pending_at": 90.0}), \
                patch("services.history.frame_context.db.save_frame_context") as save, \
                patch("services.history.frame_context.db.prune_frame_analyses") as prune:
            result = await FrameContextRunner(source, ollama).summarize_once()

        self.assertEqual(result["source_generation"], 4)
        self.assertEqual(result["frames_included"], 1)
        self.assertEqual(result["pending_frames"], 3)
        save.assert_called_once()
        call = ollama.chat.await_args
        self.assertEqual(call.args[1], ollama_schema())
        self.assertIn("incomplete", call.args[0][0]["content"])
        facts = json.loads(call.args[0][1]["content"])
        self.assertEqual(facts["coverage"]["pending_frames"], 3)
        self.assertEqual(facts["observations"][0]["analysis_status"], "partial")
        prune.assert_called_once()

    async def test_empty_window_does_not_call_text_model_or_replace_context(self):
        source = Mock()
        source.status.return_value = {"generation": 2}
        ollama = Mock()
        ollama.chat = AsyncMock()
        with patch("services.history.frame_context.db.recent_frame_analyses", return_value=[]), \
                patch("services.history.frame_context.db.save_frame_context") as save, \
                patch("services.history.frame_context.db.prune_frame_analyses") as prune:
            self.assertIsNone(await FrameContextRunner(source, ollama).summarize_once())
        ollama.chat.assert_not_awaited()
        save.assert_not_called()
        prune.assert_called_once()

