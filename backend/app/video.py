"""Frame acquisition: IP/RTSP/HTTP streams, local webcams and uploaded video files.

One background thread continuously reads the active source and keeps only the
newest frame, so the analysis side never sees stale buffered frames from a
slow consumer.
"""
import os
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

# Must be set before cv2 is imported: force RTSP over TCP (far fewer dropped packets).
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ALLOWED_SCHEMES = {"rtsp", "rtsps", "http", "https", "rtmp"}
RING_EVERY = 2.0  # seconds between frames stored for chat context
RING_SIZE = 5
FRAME_STALE_AFTER = 10.0
log = logging.getLogger("video")


@dataclass(frozen=True)
class FrameSnapshot:
    frame: np.ndarray
    kind: str
    label: str
    path: str | None
    position: float
    captured_at: float
    generation: int
    frame_number: int = 0
    connection_generation: int = 0


def resize_max(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def encode_jpeg(frame: np.ndarray, max_side: int = 0, quality: int = 80) -> bytes:
    if max_side:
        frame = resize_max(frame, max_side)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def validate_stream_url(url: str) -> str:
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError("Stream URL must look like rtsp://host/path or http(s)://host/path")
    return url


class VideoSource:
    def __init__(self, end_behavior: Literal["stop", "loop"] = "stop", playback_rate: float = 1.0) -> None:
        if end_behavior not in ("stop", "loop"):
            raise ValueError("Video end behavior must be stop or loop.")
        if not math.isfinite(playback_rate) or not 0 < playback_rate <= 1:
            raise ValueError("Video playback rate must be greater than zero and at most one.")
        self._end_behavior = end_behavior
        self._playback_rate = playback_rate
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._generation = 0
        self._connection_generation = 0
        self._reset()

    def _reset(self) -> None:
        self._generation += 1
        self.kind: str | None = None  # stream | webcam | file
        self.label = ""
        self.path: str | None = None  # file source only
        self.connected = False
        self.completed = False
        self.error: str | None = None
        self.fps = 0.0
        self.width = 0
        self.height = 0
        self.duration = 0.0
        self.position = 0.0
        self._frame: np.ndarray | None = None
        self._frame_time = 0.0
        self._frame_id = 0
        self._ring: deque[tuple[float, np.ndarray]] = deque(maxlen=RING_SIZE)
        self._last_ring = 0.0

    # ---- control -------------------------------------------------------
    def open(self, kind: str, target: str, label: str) -> None:
        self.close()
        with self._lock:
            self._reset()
            self.kind = kind
            self.label = label
            if kind == "file":
                self.path = target
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(self._stop, kind, target), daemon=True, name="video-reader"
            )
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self.connected = False
        worker = self._thread
        if worker and worker.is_alive():
            worker.join(timeout=3)
        with self._lock:
            self._thread = None
            self._reset()

    # ---- reader thread -------------------------------------------------
    def _open_capture(self, kind: str, target: str) -> cv2.VideoCapture:
        if kind == "webcam":
            return cv2.VideoCapture(int(target))
        if kind == "stream":
            return cv2.VideoCapture(
                target,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000],
            )
        return cv2.VideoCapture(target)

    def _run(self, stop: threading.Event, kind: str, target: str) -> None:
        while not stop.is_set():
            try:
                self._read_loop(stop, kind, target)
                return
            except (cv2.error, ValueError, OSError) as e:
                log.warning("Video capture failed (%s)", type(e).__name__)
                self._set_error(stop, f"Video capture failed: {type(e).__name__}. Check source and codec support.")
                if kind == "file" or stop.wait(5):
                    return

    def _read_loop(self, stop: threading.Event, kind: str, target: str) -> None:
        backoff = 1.0
        while not stop.is_set():
            cap = self._open_capture(kind, target)
            try:
                opened = cap.isOpened()
                if opened:
                    self._consume_capture(stop, kind, cap)
            finally:
                cap.release()
            if not opened:
                self._set_error(stop, "Could not open the source. Check the URL/device and network access.")
                if kind == "file":
                    return
                if stop.wait(backoff):
                    return
                backoff = min(backoff * 2, 15)
                continue

            if stop.is_set():
                return
            if kind == "file":
                return
            with self._lock:
                if not stop.is_set():
                    self.connected = False
            self._set_error(stop, "Connection lost, reconnecting...")
            if stop.wait(backoff):
                return

    def _consume_capture(self, stop: threading.Event, kind: str, cap: cv2.VideoCapture) -> None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        is_file = kind == "file"
        if not math.isfinite(fps) or fps <= 0 or fps > 120:
            fps = 25.0
        with self._lock:
            if stop.is_set():
                return
            self._connection_generation += 1
            self.connected = True
            self.error = None
            self._frame = None
            self._frame_time = 0.0
            self.fps = fps
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            self.duration = frames / fps if is_file and math.isfinite(frames) and frames > 0 else 0.0

        next_t = time.monotonic()
        published = False
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_file:
                    if not published:
                        self._set_error(stop, "The video contains no readable frames.")
                        return
                    if self._end_behavior == "stop":
                        with self._lock:
                            if not stop.is_set():
                                self.connected = False
                                self.completed = True
                        return
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                        self._set_error(stop, "Could not restart the video at the loop boundary.")
                        return
                    with self._lock:
                        if stop.is_set():
                            return
                        self._connection_generation += 1
                        self._frame = None
                        self._frame_time = 0.0
                        self._ring.clear()
                        self._last_ring = 0.0
                    next_t = time.monotonic()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        self._set_error(stop, "Could not read the restarted video.")
                        return
                else:
                    break
            self._publish(stop, frame, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if is_file else 0.0)
            published = True
            if is_file:
                next_t += 1.0 / (fps * self._playback_rate)
                delay = next_t - time.monotonic()
                if delay > 0:
                    stop.wait(delay)
                else:
                    next_t = time.monotonic()

    def _set_error(self, stop: threading.Event, msg: str) -> None:
        with self._lock:
            if not stop.is_set():
                self.connected = False
                self.error = msg

    def _publish(self, stop: threading.Event, frame: np.ndarray, position: float) -> None:
        now = time.monotonic()
        with self._lock:
            if stop.is_set():
                return
            self._frame = frame
            self._frame_time = time.time()
            self._frame_id += 1
            self.height, self.width = frame.shape[:2]
            self.position = position
            if now - self._last_ring >= RING_EVERY:
                self._last_ring = now
                self._ring.append((time.time(), resize_max(frame, 768)))

    # ---- consumers -----------------------------------------------------
    def latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._frame_id, self._frame if self._fresh() else None

    def latest_with_metadata(self) -> tuple[int, np.ndarray, float, int, int] | None:
        """Return one immutable-by-convention frame reference with capture and connection identity."""
        with self._lock:
            if not self._fresh() or self._frame is None:
                return None
            return (
                self._frame_id,
                self._frame,
                self._frame_time,
                self._generation,
                self._connection_generation,
            )

    def _fresh(self) -> bool:
        return self.connected and (not self._frame_time or time.time() - self._frame_time <= FRAME_STALE_AFTER)

    def chat_snapshot(self) -> FrameSnapshot | None:
        """Freeze the frame and its source metadata together, before waiting for model access."""
        with self._lock:
            if not self._fresh() or self.kind is None or self._frame is None:
                return None
            return FrameSnapshot(self._frame.copy(), self.kind, self.label, self.path,
                                 self.position, self._frame_time, self._generation,
                                 self._frame_id, self._connection_generation)

    def recent_frames(self, n: int = 4) -> list[np.ndarray]:
        """Latest frame plus a few earlier ones (oldest first) for chat context."""
        with self._lock:
            frames = [f for _, f in self._ring][-(n - 1):] if n > 1 else []
            if self._frame is not None:
                frames.append(self._frame)
            return [f.copy() for f in frames]

    def sample_file(self, n: int = 6) -> list[tuple[float, np.ndarray]]:
        """Evenly spaced frames across the whole uploaded video."""
        if self.kind != "file" or not self.path:
            return []
        cap = cv2.VideoCapture(self.path)
        out: list[tuple[float, np.ndarray]] = []
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if total <= 0:
                return []
            for i in range(n):
                idx = int((i + 0.5) * total / n)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok:
                    out.append((idx / fps, resize_max(frame, 768)))
        finally:
            cap.release()
        return out

    def status(self) -> dict:
        with self._lock:
            return {
                "generation": self._generation,
                "connection_generation": self._connection_generation,
                "active": self.kind is not None,
                "kind": self.kind,
                "label": self.label,
                "connected": self._fresh(),
                "completed": self.completed,
                "error": ("No fresh camera frame; waiting for the source." if self.connected and not self._fresh()
                          else self.error),
                "fps": round(self.fps, 1),
                "width": self.width,
                "height": self.height,
                "duration": round(self.duration, 1),
                "position": round(self.position, 1),
            }
