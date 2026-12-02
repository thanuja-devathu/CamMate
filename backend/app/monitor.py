"""Live monitoring: sampling, detector-driven count rules, reference-image checks, alert delivery and the WebSocket hub."""
import asyncio
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Callable, ParamSpec, TypeVar

import cv2
import numpy as np
from fastapi import HTTPException, WebSocket
from pydantic import ValidationError

from core.auth import JWTAuthenticator, UserRole
from core.event_access import event_view
from . import db
from .config import get_settings
from .detector import Detector
from .faces import FaceEngine
from .fastrules import OP_TEXT, parse_count_rule, plural, single_frame_limitation
from .model_contracts import MATCH_SCHEMA, MATCH_SYSTEM, ReferenceVerdict, parse_json
from .ollama_client import OllamaClient, OllamaError, b64
from .ntfy import Ntfy, NtfyError
from .telegram import Telegram, TelegramError
from .video import VideoSource, encode_jpeg
from .frame_pipeline import FramePipeline

log = logging.getLogger("monitor")
P = ParamSpec("P")
T = TypeVar("T")


class Hub:
    """Fan-out of events to connected browser WebSockets."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self._credentials: dict[WebSocket, tuple[JWTAuthenticator, str]] = {}

    async def add(
        self, ws: WebSocket, authenticator: JWTAuthenticator, token: str,
        subprotocol: str | None = None,
    ) -> None:
        authenticator.authenticate(token)
        await ws.accept(subprotocol=subprotocol)
        self._credentials[ws] = (authenticator, token)
        self.clients.add(ws)

    def remove(self, ws: WebSocket) -> None:
        self.clients.discard(ws)
        self._credentials.pop(ws, None)

    async def broadcast(self, message: dict) -> None:
        async def send(ws: WebSocket) -> None:
            credentials = self._credentials.get(ws)
            if credentials is None:
                self.remove(ws)
                return
            authenticator, token = credentials
            try:
                principal = authenticator.authenticate(token)
            except HTTPException:
                self.remove(ws)
                return
            if "event_type" in message:
                visible = event_view(message, principal.role)
            elif principal.role is UserRole.ADMIN:
                visible = message
            elif message.get("type") in {"event", "event_update"}:
                visible = {"type": "generic_alert"}
            else:
                visible = None
            if visible is None:
                return
            payload = json.dumps(visible)
            try:
                await asyncio.wait_for(ws.send_text(payload), timeout=2)
            except Exception as e:  # disconnected or unresponsive browser
                log.debug("Removing WebSocket client: %s", e)
                self.remove(ws)

        await asyncio.gather(*(send(ws) for ws in list(self.clients)))


def frame_tiles(frame: np.ndarray, side: int, quality: int, overlap: float = 0.15) -> list[bytes]:
    """Four overlapping quadrants of the full frame, each encoded at `side` px (about 2x the full-frame detail)."""
    height, width = frame.shape[:2]
    half_w, half_h = int(width * (0.5 + overlap / 2)), int(height * (0.5 + overlap / 2))
    tiles = []
    for y in (0, height - half_h):
        for x in (0, width - half_w):
            tiles.append(encode_jpeg(frame[y:y + half_h, x:x + half_w], side, quality))
    return tiles


def _count_evidence(comparison, count: int) -> str:
    if comparison.label.endswith("-presenting people"):
        presentation = comparison.label.removesuffix(" people")
        observed = f"{count} people who appear {presentation}"
        required = f"{OP_TEXT[comparison.op]} {comparison.n} {comparison.label}"
    else:
        observed = f"{count} {plural(comparison.label, count)}"
        required = f"{OP_TEXT[comparison.op]} {comparison.n} {plural(comparison.label, comparison.n)}"
    return f"Estimated in this image: {observed}. Alert condition: {required}."


class Monitor:
    def __init__(self, source: VideoSource, ollama: OllamaClient,
                 llm_lock: asyncio.Lock | asyncio.Semaphore, hub: Hub,
                 detector: Detector, telegram: Telegram, ntfy: Ntfy, faces: FaceEngine | None = None) -> None:
        self.s = get_settings()
        self.faces = faces
        self.telegram = telegram
        self.ntfy = ntfy
        self.source = source
        self.detector = detector
        self.ollama = ollama
        self.llm_lock = llm_lock
        self.hub = hub
        self.rule_state: dict[int, dict] = {}
        self.people_count: int | None = None
        self.summary = ""
        self.last_run = 0.0
        self.last_error: str | None = None
        self.analyses = 0
        self.busy = False
        self._last_source_key: tuple | None = None
        self._tasks: set[asyncio.Task] = set()
        self._generation = 0
        self._rule_versions: dict[int, int] = {}
        self._last_instant_check = 0.0
        self._processing_frames: dict[int, dict] = {}
        self._face_executor: ThreadPoolExecutor | None = None
        self._vision_executor: ThreadPoolExecutor | None = None
        self.pipeline = FramePipeline(self)
        self._sample_generation: tuple[int, int] | None = None
        self._sample_source_key = ""

    # ---- lifecycle ---------------------------------------------------------
    async def run(self) -> None:
        tasks = [
            asyncio.create_task(self._instant_run()),
            asyncio.create_task(self._sample_frames()),
            asyncio.create_task(self.pipeline.run()),
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with suppress(asyncio.CancelledError):
                    await task

    async def close(self) -> None:
        tasks = list(self._tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)  # callbacks log any task failures
        executors = (self._face_executor, self._vision_executor)
        self._face_executor = self._vision_executor = None
        await asyncio.gather(*(asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)
                               for executor in executors if executor is not None))

    async def _face_call(self, func: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        if self._face_executor is None:
            self._face_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cammate-face")
        return await asyncio.get_running_loop().run_in_executor(self._face_executor, partial(func, *args, **kwargs))

    async def _vision_call(self, func: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        if self._vision_executor is None:
            self._vision_executor = ThreadPoolExecutor(
                max_workers=self.s.monitor_analysis_workers + 1,
                thread_name_prefix="cammate-vision",
            )
        return await asyncio.get_running_loop().run_in_executor(self._vision_executor, partial(func, *args, **kwargs))

    async def _instant_run(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            try:
                await self._instant_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("instant rule tick failed")
                await asyncio.sleep(5)

    def invalidate_rule(self, rule_id: int) -> None:
        self._rule_versions[rule_id] = self._rule_versions.get(rule_id, 0) + 1
        state = self.rule_state.get(rule_id)
        if state:
            self._interrupt(state, "Rule paused or changed; awaiting a fresh check.")

    @staticmethod
    def _interrupt(state: dict, reason: str) -> None:
        state.update(streak=0, scores=[], original_scores=[], since=None, active=False, reason=reason)

    def _is_current(self, rule: dict, generation: int) -> bool:
        if generation != self._generation or rule.get("_version", 0) != self._rule_versions.get(rule["id"], 0):
            return False
        current = db.get_rule(rule["id"])
        return current is not None and current["enabled"]

    async def _sample_frames(self) -> None:
        last_frame = None
        while True:
            try:
                snapshot = self.source.chat_snapshot()
                identity = (snapshot.generation, snapshot.captured_at) if snapshot else None
                if snapshot is not None and identity != last_frame:
                    source_identity = (snapshot.generation, snapshot.connection_generation)
                    if source_identity != self._sample_generation:
                        self._sample_generation = source_identity
                        self._sample_source_key = uuid.uuid4().hex
                    frame_jpeg = await self._vision_call(
                        encode_jpeg, snapshot.frame, 0, self.s.jpeg_quality
                    )
                    await asyncio.to_thread(
                        db.enqueue_frame_analysis,
                        snapshot.generation,
                        snapshot.captured_at,
                        snapshot.position if snapshot.kind == "file" else None,
                        snapshot.kind,
                        snapshot.label,
                        frame_jpeg,
                        source_key=self._sample_source_key,
                        metadata={
                            "source_frame_number": snapshot.frame_number,
                            "connection_generation": snapshot.connection_generation,
                            **(self.pipeline.capture_metadata(snapshot) if self.pipeline.capture_metadata else {}),
                        },
                    )
                    last_frame = identity
            except Exception as e:  # noqa: BLE001
                self.last_error = f"Frame sampling failed: {type(e).__name__}: {e}"
                log.exception("Frame sampling failed")
            await asyncio.sleep(1.0 / self.s.monitor_sample_fps)

    def status(self) -> dict:
        detector_counts = self.detector.counts()
        queue = db.frame_analysis_queue_status()
        source_generation = self.source.status().get("generation", self._generation)
        processing_frame = self.processing_frame_status()
        return {
            "people_count": detector_counts.get("person", 0) if detector_counts is not None else self.people_count,
            "summary": self.summary,
            "last_run": self.last_run or None,
            "last_error": self.last_error,
            "analyses": self.analyses,
            "busy": bool(self._processing_frames),
            "sample_interval": 1.0 / self.s.monitor_sample_fps,
            "queued_samples": queue["pending"],
            "dropped_samples": 0,
            "frame_queue": queue,
            "frame_context": db.get_frame_context(source_generation),
            "analysis_workers": self.s.monitor_analysis_workers,
            "pipeline": self.pipeline.status(),
            "analysis_frame": processing_frame,
            "rules": {rule_id: {"active": state["active"], "streak": state["streak"], "reason": state["reason"]}
                      for rule_id, state in self.rule_state.items()},
        }

    def processing_frame_status(self) -> dict | None:
        if not self._processing_frames:
            return None
        job_id = min(self._processing_frames)
        frame = self._processing_frames[job_id]
        components = db.frame_component_results(job_id)
        return {
            "id": job_id,
            "captured_at": frame["captured_at"],
            "position": frame["position"],
            "stage": frame["stage"],
            "workers_active": len(self._processing_frames),
            "state": "processing",
            "components": {name: {"ready": value["state"] == "completed", "state": value["state"],
                                   "error": value["error"]}
                           for name, value in components.items()},
        }

    def processing_frame_jpeg(self, job_id: int) -> bytes | None:
        frame = self._processing_frames.get(job_id)
        return frame["frame_jpeg"] if frame is not None else None

    def reset(self) -> None:
        """Forget per-source state (called when the source changes)."""
        self._generation += 1
        self.people_count = None
        self.summary = ""
        self.last_run = 0.0
        self.last_error = None
        self.busy = False
        self.rule_state.clear()
        self._last_instant_check = 0.0

    # ---- analysis ----------------------------------------------------------
    async def _instant_tick(self) -> None:
        """Evaluate plain count rules from the detector's live counts, without waiting for model analysis."""
        source_status = self.source.status()
        rules = [rule for rule in db.list_rules() if rule["enabled"]]
        for rule in rules:
            rule["_version"] = self._rule_versions.get(rule["id"], 0)
        active_ids = {rule["id"] for rule in rules}
        for rule_id in list(self.rule_state):
            if rule_id not in active_ids:
                del self.rule_state[rule_id]
        if not source_status["connected"]:
            for state in self.rule_state.values():
                self._interrupt(state, "Source disconnected; waiting for fresh frames.")
            return
        rules = [rule for rule in rules if rule.get("ref_kind") != "face"]  # judged by the face worker
        if not rules or not self.detector.enabled:
            return
        frame = self.source.latest()[1]
        if frame is None:
            for state in self.rule_state.values():
                self._interrupt(state, "Waiting for a fresh source frame.")
            return
        # Only fresh detections from a model with the required labels can answer count rules.
        counts = self.detector.counts()
        instant = []
        for rule in rules:
            count_rule = parse_count_rule(rule["instruction"]) if not rule["ref_image"] else None
            if count_rule and counts is not None and self.detector.supports(count_rule.labels):
                instant.append(rule)
            elif count_rule:
                state = self.rule_state.get(rule["id"])
                if state:
                    if state.get("evaluation") != "vision":
                        state["since"], state["streak"], state["active"] = None, 0, False
                    state["evaluation"] = "vision"
        if instant:
            await self._eval_instant(instant, frame)

    async def _eval_instant(self, rules: list[dict], frame: np.ndarray) -> bool:
        count_snapshot = getattr(self.detector, "count_snapshot", None)
        observation = count_snapshot() if count_snapshot is not None else None
        if count_snapshot is not None and observation is None:
            return False
        snapshot, counts = observation if observation is not None else (None, self.detector.counts())
        if counts is None:  # detector not ready or its data is stale: do not guess
            return False
        generation = self._generation
        now = time.monotonic()
        gap = self._last_instant_check and now - self._last_instant_check > 2
        self._last_instant_check = now
        for rule in rules:
            if not self._is_current(rule, generation):
                continue
            count_rule = parse_count_rule(rule["instruction"])
            if count_rule is None:
                raise ValueError("Instant evaluation requires a plain count rule")
            state = self.rule_state.setdefault(rule["id"], {"streak": 0, "active": False, "last_fired": 0.0, "reason": ""})
            if state.get("evaluation") != "instant":
                state["since"], state["streak"], state["active"] = None, 0, False
            state["evaluation"] = "instant"
            if gap:
                state["since"] = None
            total = count_rule.count(counts)
            state["reason"] = f"{total} {plural(count_rule.label, total)} detected (rule: {count_rule.describe()})"
            if not count_rule.matches(total):
                state["since"], state["active"] = None, False
                continue
            if state.get("since") is None:
                state["since"] = now
            held = now - state["since"] >= self.s.instant_hold_seconds
            if held and (not state["last_fired"] or now - state["last_fired"] >= rule["cooldown"]):
                msg = f"{total} {plural(count_rule.label, total)} detected ({count_rule.describe()})"
                extra = None
                if snapshot is not None:
                    frame = snapshot.frame
                    delay = max(0, time.time() - snapshot.captured_at)
                    captured = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(snapshot.captured_at))
                    msg += f" [Captured {captured}; analysis delay {delay:.1f}s]"
                    extra = {"captured_at": snapshot.captured_at, "alert_delay_seconds": delay,
                             "source_frame_number": snapshot.frame_number, "source_key": self._sample_source_key}
                await self.fire(rule["id"], rule["name"], msg, rule["actions"], frame,
                                {"telegram": rule.get("telegram_chat_id"), "ntfy": rule.get("ntfy_topic")},
                                **({"extra": extra} if extra is not None else {}))
                state["active"], state["last_fired"] = True, now
        return True

    async def _eval_ref_rule(self, frame_jpg: bytes, rule: dict, captured_at: float | None = None,
                             position: float | None = None, *, correlated: bool = False) -> tuple[bool | None, str]:
        generation = self._generation
        limitation = single_frame_limitation(rule["instruction"])
        if limitation:
            return None, limitation
        ref_path = self.s.data_dir / "refs" / rule["ref_image"]
        if not ref_path.exists():
            raise OllamaError(f"Reference image missing for rule {rule['id']}")
        ref_frame = await self._vision_call(cv2.imread, str(ref_path))
        if ref_frame is None:
            raise OllamaError(f"Reference image unreadable for rule {rule['id']}")
        ref_jpg = await self._vision_call(encode_jpeg, ref_frame, self.s.frame_max_side, self.s.jpeg_quality)
        messages = [
            {"role": "system", "content": MATCH_SYSTEM},
            {"role": "user", "content": f"Look for: {rule['instruction']}", "images": [b64(ref_jpg), b64(frame_jpg)]},
        ]
        if not correlated and (generation != self._generation
                               or rule.get("_version", 0) != self._rule_versions.get(rule["id"], 0)):
            return None, "Rule or source changed while waiting for the model."
        async with self.llm_lock:
            raw = await self.ollama.chat(messages, MATCH_SCHEMA)
        try:
            verdict = ReferenceVerdict.model_validate(parse_json(raw))
        except (json.JSONDecodeError, ValidationError) as e:
            raise OllamaError(f"Model returned an invalid reference response: {e}") from e
        return verdict.match, verdict.evidence

    # ---- alerts ------------------------------------------------------------
    async def fire(self, rule_id: int | None, rule_name: str, message: str, actions: list[str],
                   frame: np.ndarray | None, targets: dict[str, str | None] | None = None,
                   extra: dict | None = None) -> dict:
        snapshot_name = None
        snap_path: Path | None = None
        if frame is not None:
            snapshot_name = f"event_{uuid.uuid4().hex}.jpg"
            snap_path = self.s.data_dir / "snapshots" / snapshot_name
            try:
                snap_path.write_bytes(encode_jpeg(frame, 1280, 85))
            except OSError as error:  # a full disk must not silence the alert itself
                log.error("Could not save snapshot %s: %s; sending the alert without a picture", snap_path, error)
                snapshot_name = snap_path = None
        event_id = db.add_event(rule_id, rule_name, message, snapshot_name, actions, extra)
        event = db.get_event(event_id)
        await self.hub.broadcast({"type": "event", "event": event})
        task = asyncio.create_task(self._run_actions(event_id, rule_name, message, actions, snap_path, targets or {}))
        self._tasks.add(task)
        task.add_done_callback(self._action_done)
        return event  # type: ignore[return-value]

    def _action_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("Alert delivery task failed", exc_info=task.exception())

    async def _run_actions(self, event_id: int, rule_name: str, message: str, actions: list[str],
                           snap_path: Path | None, targets: dict[str, str | None]) -> None:
        results: dict[str, str] = {}
        if "alarm" in actions:
            results["alarm"] = "triggered in the dashboard"
        when = time.strftime("%Y-%m-%d %H:%M:%S")

        async def deliver(channel: str, send) -> None:
            target = targets.get(channel)
            if not target:
                results[channel] = f"skipped: no {channel} recipient on this rule"
                return
            try:
                results[channel] = await send(target)
            except (TelegramError, NtfyError) as e:
                results[channel] = f"failed: {e}"

        jobs = []
        if "telegram" in actions:
            text = f"🚨 {rule_name}\n{message}\n🕒 {when}"
            jobs.append(deliver("telegram", lambda target: self.telegram.send(target, text, snap_path)))
        if "ntfy" in actions:
            jobs.append(deliver("ntfy", lambda target: self.ntfy.send(target, rule_name, f"{message}\n{when}", snap_path)))
        if jobs:
            await asyncio.gather(*jobs)
        db.set_event_results(event_id, results)
        event = db.get_event(event_id)
        if event is not None:
            await self.hub.broadcast({"type": "event_update", "event": event})
