"""Build a rolling text summary from persisted per-frame visual analyses."""

import asyncio
import json
import logging
import time
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

from app import db
from app.ollama_client import OllamaClient
from app.video import VideoSource

log = logging.getLogger("frame-context")


class FrameContextAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    context: StrictStr = Field(min_length=1, max_length=4000)


def ollama_schema() -> dict:
    """The answer schema as Ollama accepts it: its grammar compiler rejects large maxLength limits.

    The limit is still enforced by FrameContextAnswer when the reply is validated.
    """
    schema = FrameContextAnswer.model_json_schema()
    for field in schema["properties"].values():
        field.pop("maxLength", None)
    return schema


class FrameContextRunner:
    def __init__(
        self,
        source: VideoSource,
        ollama: OllamaClient,
        interval_seconds: float = 300.0,
        retention_seconds: float = 86400.0,
    ):
        if interval_seconds <= 0 or retention_seconds <= 0:
            raise ValueError("Frame context interval and retention must be positive.")
        self._source = source
        self._ollama = ollama
        self._interval = interval_seconds
        self._retention = retention_seconds

    async def run(self) -> None:
        while True:
            try:
                await self.summarize_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Could not update the rolling one-hour frame context.")
            await asyncio.sleep(self._interval)

    async def summarize_once(self) -> dict | None:
        source = self._source.status()
        generation = source["generation"]
        end_at = time.time()
        start_at = end_at - 3600
        await asyncio.to_thread(db.prune_frame_analyses, end_at - self._retention)
        records = await asyncio.to_thread(db.recent_frame_analyses, start_at, 3600, generation)
        if not records:
            return None

        queue = await asyncio.to_thread(db.frame_analysis_queue_status)
        observations = []
        for record in records:
            result = record["result"] or {}
            observations.append({
                "time_utc": datetime.fromtimestamp(record["captured_at"], timezone.utc).isoformat(),
                "position_seconds": record["position"],
                "scene": result.get("summary", ""),
                "people_count_estimate": result.get("people_count"),
                "activities": result.get("activities", []),
                "weapon_assessment": result.get("weapon"),
                "frame_quality": result.get("frame_quality", "unknown"),
                "rule_verdicts": result.get("rules", []),
                "analysis_status": result.get("status", "unknown"),
                "errors": result.get("errors", []),
            })
        coverage = {
            "window_start_utc": datetime.fromtimestamp(start_at, timezone.utc).isoformat(),
            "window_end_utc": datetime.fromtimestamp(end_at, timezone.utc).isoformat(),
            "completed_frames_included": len(observations),
            "pending_frames": queue["pending"],
            "processing_frames": queue["processing"],
            "oldest_pending_at": queue["oldest_pending_at"],
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "Summarize only the supplied camera-frame observations for a human operator. "
                    "Return JSON matching the schema. Describe recurring visible conditions and rule "
                    "verdicts without inventing motion, identity, causation, or facts between sampled frames. "
                    "Uncertain and partial results are not confirmed facts. State that coverage is incomplete "
                    "when pending or processing frames exist, or when observations have partial/error status. "
                    "Keep the context concise and useful for follow-up questions."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"coverage": coverage, "observations": observations}, separators=(",", ":")),
            },
        ]
        raw = await self._ollama.chat(messages, ollama_schema())
        try:
            answer = FrameContextAnswer.model_validate_json(raw)
        except ValidationError as error:
            raise ValueError(f"Text model returned an invalid rolling-context response: {error}") from error
        actual_start = min(record["captured_at"] for record in records)
        actual_end = max(record["captured_at"] for record in records)
        await asyncio.to_thread(
            db.save_frame_context,
            generation,
            answer.context,
            actual_start,
            actual_end,
            len(records),
        )
        return {
            "source_generation": generation,
            "context": answer.context,
            "start_at": actual_start,
            "end_at": actual_end,
            "frames_included": len(records),
            "pending_frames": queue["pending"],
        }
