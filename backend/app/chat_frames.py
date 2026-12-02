"""Bounded, explicit frame selection for chat; evidence contains the exact JPEGs sent to Ollama."""
import base64
import json
import re
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone

import cv2
import numpy as np

from .video import FrameSnapshot, encode_jpeg

_TIME = r"(?:\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:seconds?|secs?|s)\b)"
_RANGE = re.compile(rf"\b(?:between|from)\s+({_TIME})\s+(?:and|to|until|-)\s*({_TIME})(?![\w:])", re.I)
_AT = re.compile(rf"\b(?:at|timestamp)\s+({_TIME})(?![\w:])", re.I)
_WHOLE = re.compile(r"\b(?:whole|entire|full)\s+(?:video|clip|recording)\b", re.I)
MAX_SAMPLES = 6


class FrameSelectionError(ValueError):
    pass


class ChatContextError(ValueError):
    pass


class EvidenceCache:
    """Short-lived server-owned evidence; tokens never accept replacement images from clients."""

    def __init__(self, max_bytes: int = 32 * 1024 * 1024, ttl: float = 1800) -> None:
        self.max_bytes = max_bytes
        self.ttl = ttl
        self._entries: OrderedDict[str, tuple[float, int, dict]] = OrderedDict()
        self._bytes = 0

    def _expire(self) -> None:
        now = time.monotonic()
        for token, (created, size, _) in list(self._entries.items()):
            if now - created >= self.ttl:
                del self._entries[token]
                self._bytes -= size

    def remember(self, evidence: dict) -> dict:
        self._expire()
        token = uuid.uuid4().hex
        evidence = {**evidence, "context_id": token}
        size = len(json.dumps(evidence).encode())
        if size > self.max_bytes:
            raise ChatContextError("Analysis frames exceed the conversation cache limit. Request fewer frames.")
        while self._entries and (self._bytes + size > self.max_bytes or len(self._entries) >= 32):
            _, (_, removed_size, _) = self._entries.popitem(last=False)
            self._bytes -= removed_size
        self._entries[token] = (time.monotonic(), size, evidence)
        self._bytes += size
        return evidence

    def recall(self, token: str, generation: int, allow_other_source: bool = False) -> dict:
        self._expire()
        entry = self._entries.get(token)
        if entry is None:
            raise ChatContextError("Previous analysis frames expired or the server restarted. Choose Latest feed and ask again.")
        _, _, evidence = entry
        if evidence["source_generation"] != generation and not allow_other_source:
            raise ChatContextError("The video source changed. Choose Latest feed to start a new analysis.")
        return {**evidence, "note": "Reusing the previous analysis frames for this follow-up, not the current playback."}


def requests_new_frames(question: str) -> bool:
    scope, _ = _selection(question)
    return scope != "current" or bool(re.search(
        r"\b(?:now|currently|latest|current\s+(?:frame|feed|scene)|new\s+(?:frame|analysis)|live\s+feed)\b",
        question, re.I))


def _seconds(text: str) -> float:
    if ":" not in text:
        return float(re.sub(r"\s*(?:seconds?|secs?|s)$", "", text, flags=re.I))
    parts = [float(part) for part in text.split(":")]
    if any(part >= 60 for part in parts[1:]):
        raise FrameSelectionError("Invalid timestamp. Use MM:SS or HH:MM:SS, with seconds/minutes below 60.")
    result = 0.0
    for part in parts:
        result = result * 60 + part
    return result


def _selection(question: str) -> tuple[str, list[float]]:
    # A specific time/range takes precedence over a mention of the whole video.
    if match := _RANGE.search(question):
        start, end = (_seconds(timestamp) for timestamp in match.groups())
        if end <= start:
            raise FrameSelectionError("The end of the video range must be after its start.")
        return "range", [start + (end - start) * i / (MAX_SAMPLES - 1) for i in range(MAX_SAMPLES)]
    if match := _AT.search(question):
        return "timestamp", [_seconds(match.group(1))]
    if re.search(r"\b(?:at|timestamp|from|between)\s+[-\d]", question, re.I):
        raise FrameSelectionError("Use a timestamp such as 'at 00:30' or a range such as 'between 00:10 and 00:20'.")
    if _WHOLE.search(question):
        return "whole_video", []
    return "current", []


def _sample_video(path: str | None, scope: str, targets: list[float]) -> list[tuple[float, np.ndarray]]:
    if not path:
        raise FrameSelectionError("No uploaded video is available for that time request.")
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise FrameSelectionError("The uploaded video is no longer available. Ask again using the current source.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise FrameSelectionError("Cannot read the video's timing; use a current-frame question instead.")
        duration = total / fps
        if scope == "whole_video":
            targets = [(i + 0.5) * duration / MAX_SAMPLES for i in range(MAX_SAMPLES)]
        if any(target < 0 or target >= duration for target in targets):
            raise FrameSelectionError(f"Requested time is outside this video (duration {duration:.2f} seconds).")
        out = []
        seen = set()
        for target in targets:
            index = min(total - 1, round(target * fps))
            if index in seen:
                continue
            seen.add(index)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise FrameSelectionError(f"Cannot seek to {target:.2f} seconds in this video.")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise FrameSelectionError(f"Cannot decode the requested frame at {target:.2f} seconds.")
            actual_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if actual_time <= 0 and index > 0:
                actual_time = index / fps
            out.append((actual_time, frame))
        return out
    finally:
        cap.release()


def build_evidence(snapshot: FrameSnapshot, question: str, max_side: int, quality: int, measure=None,
                   detector_labels: tuple[str, ...] = ()) -> dict:
    scope, targets = _selection(question)
    if scope != "current" and snapshot.kind != "file":
        raise FrameSelectionError("Time requests and whole-video sampling require an uploaded video; live questions use the captured frame.")
    samples = ([(snapshot.position, snapshot.frame)] if scope == "current"
               else _sample_video(snapshot.path, scope, targets))
    captured_iso = datetime.fromtimestamp(snapshot.captured_at, timezone.utc).isoformat()
    frames = []
    for i, (position, frame) in enumerate(samples, 1):
        label = f"{position:.2f}s in video" if snapshot.kind == "file" else f"Captured {captured_iso}"
        frames.append({
            "id": i,
            "label": label,
            "video_seconds": position if snapshot.kind == "file" else None,
            "captured_at": snapshot.captured_at if scope == "current" else None,
            "detected": measure(frame) if measure else None,
            "detector_labels": list(detector_labels),
            "image": "data:image/jpeg;base64," + base64.b64encode(encode_jpeg(frame, max_side, quality)).decode(),
        })
    if scope == "current":
        note = ("One frame frozen when the question reached the server; playback may have moved on."
                if snapshot.kind == "file" else
                "One live frame frozen when the question reached the server; this is not the camera's later state.")
    else:
        note = ("Frames sampled across the whole video, not exhaustive coverage." if scope == "whole_video"
                else "Frames sampled at the requested video time(s).")
    if len(frames) > 1:
        note += " Counts must be given per frame; do not add them up or claim unique people across frames."
    return {"scope": scope, "source": snapshot.label, "source_kind": snapshot.kind,
            "source_generation": snapshot.generation, "note": note, "frames": frames}
