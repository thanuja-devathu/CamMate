"""Object detector (YOLO). Gives fast count estimates and boxes; the VLM handles open-ended queries.

Runs in its own thread on the newest frame, so the live feed boxes and counts stay current
without ever blocking the video reader or the Ollama calls.
"""
import asyncio
import logging
import os
import queue
import threading
import time
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import cv2
import numpy as np

from services.tracking.models import Detection

from .config import get_settings
from .video import FrameSnapshot, VideoSource

log = logging.getLogger("detector")

STALE_AFTER = 5.0  # seconds; older detections are not trusted
SAMPLE_QUEUE_SIZE = 8
FPS_WINDOW = 5.0


@dataclass(frozen=True)
class TrackingObservation:
    source_generation: int
    connection_generation: int
    source_frame_number: int
    captured_at: datetime
    frame: np.ndarray
    detections: tuple[Detection, ...]


class Detector:
    def __init__(self, source: VideoSource) -> None:
        self.s = get_settings()
        self.source = source
        self.enabled = self.s.yolo_enabled
        self.ready = False
        self.error: str | None = None
        self.fps = 0.0
        self._lock = threading.Lock()
        self._model = None
        self._dets: list[tuple[str, float, int, int, int, int]] = []
        self._stamp = 0.0
        self._count_snapshot: FrameSnapshot | None = None
        self._tracking_observation: TrackingObservation | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_id = -1
        self._source_generation = -1
        self._source_connection_generation = -1
        self.labels: tuple[str, ...] = ()
        self.device: str | None = None
        self.cpu_threads: int | None = None
        self.skipped_live_frames = 0
        self._last_live_key: tuple[int, int, int] | None = None
        self._live_times: deque[float] = deque()
        self._processed_times: deque[float] = deque()
        self._samples: queue.Queue[tuple[np.ndarray, Future]] = queue.Queue(maxsize=SAMPLE_QUEUE_SIZE)
        self._lifecycle_lock = threading.Lock()
        self._wake = threading.Event()
        self._load_failure: Exception | None = None
        self._load_retry_at = 0.0

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        with self._lifecycle_lock:
            if self.enabled and not self._thread and not self._stop.is_set():
                self._thread = threading.Thread(target=self._run, daemon=True, name="yolo-detector")
                self._thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop.set()
            self.ready = False
            self._fail_pending(RuntimeError("YOLO detector stopped"))
            self._wake.set()
        if self._thread:
            self._thread.join(timeout=3)

    def _load(self):
        # Keep everything (config, weights) inside the project folder.
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.s.data_dir / "yolo"))
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        self._limit_cpu_threads()
        models = self.s.data_dir / "models"
        models.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(models / self.s.yolo_model))
        # Backend initialization resets PyTorch's thread limit; restore it before warmup and inference.
        model.add_callback("on_predict_start", self._limit_cpu_threads)
        model.predict(np.zeros((64, 64, 3), np.uint8), verbose=False, device=self.s.yolo_device or None,
                      imgsz=self.s.yolo_imgsz)  # warm-up
        self.labels = tuple(model.names.values())
        self.device = str(model.predictor.device)
        return model

    def _limit_cpu_threads(self, _predictor=None) -> None:
        import torch
        torch.set_num_threads(max(1, self.s.yolo_threads))
        self.cpu_threads = torch.get_num_threads()

    def _run(self) -> None:
        model = None
        interval = 1.0 / max(0.5, self.s.yolo_fps)
        next_live = 0.0
        last_was_sample = False
        try:
            while not self._stop.is_set():
                self._wake.clear()
                source_status = self.source.status()
                if not source_status["connected"]:
                    with self._lock:
                        self._dets, self._stamp = [], 0.0
                        self._count_snapshot = None
                        self._tracking_observation = None
                if (model is None and (source_status["connected"] or not self._samples.empty())
                        and time.monotonic() >= self._load_retry_at):
                    try:
                        model = self._load()
                        with self._lifecycle_lock:
                            if self._stop.is_set():
                                break
                            self._model = model
                            self._load_failure = None
                            self.ready, self.error = True, None
                        log.info("YOLO model %s loaded", self.s.yolo_model)
                    except Exception as e:  # noqa: BLE001
                        with self._lifecycle_lock:
                            self.error = f"{type(e).__name__}: {e}"
                            self._load_failure = e
                            self._load_retry_at = time.monotonic() + 30
                            self._fail_pending(e)
                        log.warning("YOLO unavailable: %s", self.error)
                        continue

                latest = None
                now = time.monotonic()
                if model is not None and source_status["connected"] and now >= next_live:
                    latest = self.source.chat_snapshot()
                    if latest is not None:
                        if (latest.generation, latest.connection_generation, latest.frame_number) == self._last_live_key:
                            latest = None

                if model is not None and not self._samples.empty() and (latest is None or not last_was_sample):
                    try:
                        frame, future = self._samples.get_nowait()
                    except queue.Empty:
                        continue
                    if future.set_running_or_notify_cancel():
                        try:
                            result = self._predict(model, frame, self.s.yolo_conf)
                            future.set_result(self._sample_result(result))
                            self._record_processed(live=False)
                        except Exception as e:  # noqa: BLE001
                            self.error = f"{type(e).__name__}: {e}"
                            future.set_exception(e)
                    last_was_sample = True
                    continue

                if latest is not None:
                    fid, frame, captured_epoch = latest.frame_number, latest.frame, latest.captured_at
                    generation, connection_generation = latest.generation, latest.connection_generation
                    key = (generation, connection_generation, fid)
                    if self._last_live_key and self._last_live_key[:2] == key[:2]:
                        self.skipped_live_frames += max(0, fid - self._last_live_key[2] - 1)
                    self._last_live_key = key
                    self._last_id = fid
                    next_live = time.monotonic() + interval
                    last_was_sample = False
                    try:
                        confidence = self.s.yolo_conf
                        if self.s.v2_tracking_enabled:
                            confidence = min(confidence, self.s.v2_tracking_low_confidence)
                        prediction = self._predict(model, frame, confidence)
                        raw = self._raw_detections(prediction)
                        detections = [(d.label, d.confidence, *map(int, d.box))
                                      for d in raw if d.confidence >= self.s.yolo_conf]
                        with self._lock:
                            current = self.source.status()
                            if (current["connected"] and generation == current["generation"]
                                    and connection_generation == current["connection_generation"]):
                                self._dets, self._stamp = detections, time.monotonic()
                                self._count_snapshot = latest
                                self._source_generation = generation
                                self._source_connection_generation = connection_generation
                                if self.s.v2_tracking_enabled:
                                    self._tracking_observation = TrackingObservation(
                                        generation, connection_generation, fid,
                                        datetime.fromtimestamp(captured_epoch, timezone.utc), frame.copy(), tuple(raw))
                                self.error = None
                        self._record_processed(live=True)
                    except Exception as e:  # noqa: BLE001
                        self.error = f"{type(e).__name__}: {e}"
                        log.warning("YOLO inference failed: %s", e)
                    continue
                delay = min(0.02, max(0.001, next_live - now)) if now < next_live else 0.02
                self._wake.wait(delay)
        finally:
            with self._lifecycle_lock:
                self.ready = False
                self._fail_pending(RuntimeError("YOLO detector worker stopped"))

    def _predict(self, model, frame: np.ndarray, confidence: float):
        return model.predict(frame, conf=confidence, verbose=False, device=self.s.yolo_device or None,
                             imgsz=self.s.yolo_imgsz)[0]

    @staticmethod
    def _raw_detections(prediction) -> list[Detection]:
        return [
            Detection(label=prediction.names[int(class_id)], confidence=float(confidence),
                      box=tuple(float(value) for value in box), class_id=int(class_id))
            for class_id, confidence, box in zip(prediction.boxes.cls.tolist(), prediction.boxes.conf.tolist(),
                                                 prediction.boxes.xyxy.tolist())
        ]

    @classmethod
    def _sample_result(cls, prediction):
        detections = cls._raw_detections(prediction)
        counts = dict(Counter(d.label for d in detections).most_common())
        people = [(d.confidence, tuple(int(v) for v in d.box)) for d in detections if d.label == "person"]
        return counts, people

    def _record_processed(self, live: bool) -> None:
        now = time.monotonic()
        with self._lock:
            self._processed_times.append(now)
            if live:
                self._live_times.append(now)
            self.fps = self._rate(self._live_times, now)
            self._rate(self._processed_times, now)

    @staticmethod
    def _rate(times: deque[float], now: float) -> float:
        while times and now - times[0] > FPS_WINDOW:
            times.popleft()
        return round((len(times) - 1) / (now - times[0]), 1) if len(times) > 1 and now > times[0] else 0.0

    def _fail_pending(self, error: Exception) -> None:
        while True:
            try:
                _, future = self._samples.get_nowait()
            except queue.Empty:
                return
            if future.set_running_or_notify_cancel():
                future.set_exception(error)

    def _submit(self, frame: np.ndarray) -> Future:
        future = Future()
        with self._lifecycle_lock:
            if not self.enabled or self._stop.is_set() or not self._thread or not self._thread.is_alive():
                raise RuntimeError("YOLO detector unavailable")
            if self._load_failure is not None and time.monotonic() < self._load_retry_at:
                raise self._load_failure
            try:
                self._samples.put_nowait((frame.copy(), future))
            except queue.Full:
                raise RuntimeError("YOLO sample queue is full") from None
            self._wake.set()
        return future

    async def detect_sample(self, frame: np.ndarray):
        """Analyze this exact frame on the detector worker; raise if unavailable or inference fails."""
        return await asyncio.wrap_future(self._submit(frame))

    # ---- consumers -----------------------------------------------------------
    def supports(self, labels: tuple[str, ...]) -> bool:
        return self.ready and all(label in self.labels for label in labels)

    def tracking_observation(self) -> TrackingObservation | None:
        with self._lock:
            return self._tracking_observation

    def counts(self) -> dict[str, int] | None:
        """Class -> count for the current scene, or None if there is no fresh detection."""
        with self._lock:
            if not self._fresh():
                return None
            return dict(Counter(detection[0] for detection in self._dets).most_common())

    def _fresh(self) -> bool:
        source_status = self.source.status()
        return (self.ready and source_status["connected"] and self._source_generation == source_status["generation"]
                and self._source_connection_generation == source_status["connection_generation"]
                and time.monotonic() - self._stamp <= STALE_AFTER)

    def count_snapshot(self) -> tuple[FrameSnapshot, dict[str, int]] | None:
        """Return the exact fresh live inference frame and its counts, or None if unavailable."""
        with self._lock:
            if not self._fresh() or self._count_snapshot is None:
                return None
            snapshot = replace(self._count_snapshot, frame=self._count_snapshot.frame.copy())
            counts = dict(Counter(detection[0] for detection in self._dets).most_common())
            return snapshot, counts

    def detect(self, frame: np.ndarray) -> tuple[dict[str, int], list[tuple[float, tuple[int, int, int, int]]]] | None:
        """Counts per label plus (confidence, xyxy box) of every person for one frame, or None when unavailable."""
        try:
            return self._submit(frame).result()
        except Exception as e:  # noqa: BLE001
            log.warning("YOLO measurement failed: %s", e)
            return None

    def measure(self, frame: np.ndarray) -> dict[str, int] | None:
        """Box counts per label for one specific frame, or None when the detector cannot answer."""
        result = self.detect(frame)
        return None if result is None else result[0]

    def describe(self) -> str:
        current_counts = self.counts()
        if current_counts is None:
            return ""
        counts = (", ".join(f"{label}: {count}" for label, count in current_counts.items())
                  if current_counts else "no supported objects detected")
        return (f"{counts}. Supported labels: {', '.join(self.labels)}. "
                "These are estimates from a recent frame, not ground truth. Missing detections do not prove absence; "
                "objects outside the supported labels must be assessed visually.")

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        with self._lock:
            fresh = self._fresh()
            dets = list(self._dets) if fresh else []
        if not dets:
            return frame
        out = frame.copy()
        scale = max(1.0, max(out.shape[:2]) / 960)
        for label, conf, x1, y1, x2, y2 in dets:
            color = (60, 220, 90) if label == "person" else (255, 160, 60)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, max(1, int(2 * scale)))
            cv2.putText(out, f"{label} {conf:.0%}", (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * scale, color, max(1, int(1.5 * scale)), cv2.LINE_AA)
        return out

    def status(self) -> dict:
        with self._lock:
            now = time.monotonic()
            self.fps = self._rate(self._live_times, now)
            processed_fps = self._rate(self._processed_times, now)
        return {
            "enabled": self.enabled,
            "ready": self.ready,
            "model": self.s.yolo_model,
            "fps": self.fps,
            "processed_fps": processed_fps,
            "skipped_live_frames": self.skipped_live_frames,
            "device": self.device,
            "cpu_threads": self.cpu_threads,
            "imgsz": self.s.yolo_imgsz,
            "sample_queue_depth": self._samples.qsize(),
            "counts": self.counts(),
            "error": self.error,
        }
