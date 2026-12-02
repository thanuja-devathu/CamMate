import asyncio
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.config import Settings
from app.detector import Detector, SAMPLE_QUEUE_SIZE, STALE_AFTER
from app.video import FrameSnapshot


class Source:
    def __init__(self):
        self.connected = True
        self.started = time.monotonic()
        self.generation = 1
        self.connection_generation = 1
        self.value = 0

    def status(self):
        return {"connected": self.connected, "generation": self.generation,
                "connection_generation": self.connection_generation}

    def chat_snapshot(self):
        frame_id = int((time.monotonic() - self.started) * 100)
        return FrameSnapshot(frame(self.value), "file", "test", "video.mp4", frame_id / 24,
                             100.0 + frame_id, self.generation, frame_id, self.connection_generation)


class Model:
    def __init__(self):
        self.calls = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False

    def predict(self, frame, **kwargs):
        value = int(frame[0, 0, 0])
        self.calls.append((value, threading.get_ident(), kwargs))
        if self.block and value:
            self.entered.set()
            self.release.wait(3)
        if value == 254:
            raise ValueError("sample inference failed")
        time.sleep(0.01)
        boxes = type("Boxes", (), {
            "cls": np.array([0] * value),
            "conf": np.array([0.9] * value),
            "xyxy": np.array([[1, 2, 3, 4]] * value),
        })()
        return [type("Prediction", (), {"names": {0: "person"}, "boxes": boxes})()]


def frame(value):
    return np.full((2, 2, 3), value, dtype=np.uint8)


class ThreadLimitTests(unittest.TestCase):
    def test_backend_thread_reset_is_overridden_before_warmup_and_later_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            for requested in (1, 3):
                with self.subTest(threads=requested):
                    current = {"threads": 0}
                    def set_threads(value):
                        current["threads"] = value
                    torch = SimpleNamespace(set_num_threads=set_threads, get_num_threads=lambda: current["threads"])
                    callbacks, observed = [], []
                    def predict(*args, **kwargs):
                        set_threads(8)  # CPU backend setup can override the operator's initial setting.
                        for callback in callbacks:
                            callback(None)
                        observed.append(current["threads"])
                        return [SimpleNamespace()]
                    model = SimpleNamespace(
                        names={0: "person"}, predictor=SimpleNamespace(device="cpu"), predict=predict,
                        add_callback=lambda name, callback: callbacks.append(callback),
                    )
                    ultralytics = SimpleNamespace(YOLO=lambda path: model, settings=SimpleNamespace(update=Mock()))
                    settings = Settings(_env_file=None, data_dir=Path(directory), yolo_threads=requested)
                    with patch("app.detector.get_settings", return_value=settings), \
                            patch.dict(sys.modules, {"torch": torch, "ultralytics": ultralytics}):
                        detector = Detector(Source())
                        loaded = detector._load()
                        detector._predict(loaded, frame(0), 0.35)
                    self.assertEqual(observed, [requested, requested])
                    self.assertEqual(detector.cpu_threads, requested)


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.source = Source()
        self.model = Model()
        with patch("app.detector.get_settings", return_value=Settings(_env_file=None, yolo_fps=100, yolo_imgsz=320)):
            self.detector = Detector(self.source)
        self.detector._load = lambda: self.model
        self.detector.start()
        await self.wait_for(lambda: self.detector.ready)

    async def asyncTearDown(self):
        self.model.release.set()
        await asyncio.to_thread(self.detector.stop)

    async def wait_for(self, predicate):
        async def wait():
            while not predicate():
                await asyncio.sleep(0.005)
        await asyncio.wait_for(wait(), 3)

    async def test_exact_samples_single_thread_and_live_fairness(self):
        results = await asyncio.gather(*(self.detector.detect_sample(frame(i)) for i in range(1, 9)))
        self.assertEqual([result[0]["person"] for result in results], list(range(1, 9)))
        self.assertEqual(len({call[1] for call in self.model.calls}), 1)
        self.assertTrue(all(call[2]["imgsz"] == 320 for call in self.model.calls))
        kinds = [value == 0 for value, _, _ in self.model.calls]
        self.assertTrue(any(kinds[i] and not kinds[i - 1] and not kinds[i + 1]
                            for i in range(1, len(kinds) - 1)))
        status = self.detector.status()
        self.assertGreater(status["processed_fps"], 0)
        self.assertGreater(status["skipped_live_frames"], 0)

    async def test_exception_and_disconnected_source(self):
        self.source.connected = False
        with self.assertRaisesRegex(ValueError, "sample inference failed"):
            await self.detector.detect_sample(frame(254))
        self.assertEqual((await self.detector.detect_sample(frame(2)))[0], {"person": 2})

    async def test_queue_bound_and_stop_rejects_pending(self):
        self.model.block = True
        running = asyncio.create_task(self.detector.detect_sample(frame(1)))
        await self.wait_for(self.model.entered.is_set)
        pending = [asyncio.create_task(self.detector.detect_sample(frame(2))) for _ in range(SAMPLE_QUEUE_SIZE)]
        await self.wait_for(lambda: self.detector._samples.qsize() == SAMPLE_QUEUE_SIZE)
        with self.assertRaisesRegex(RuntimeError, "queue is full"):
            await self.detector.detect_sample(frame(3))
        stopping = asyncio.create_task(asyncio.to_thread(self.detector.stop))
        await self.wait_for(self.detector._stop.is_set)
        results = await asyncio.gather(*pending, return_exceptions=True)
        self.assertTrue(all(isinstance(result, RuntimeError) for result in results))
        self.model.release.set()
        await stopping
        self.assertEqual((await running)[0], {"person": 1})
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            await self.detector.detect_sample(frame(1))

    async def test_cancelled_sample_is_not_inferred(self):
        self.model.block = True
        running = asyncio.create_task(self.detector.detect_sample(frame(1)))
        await self.wait_for(self.model.entered.is_set)
        cancelled = asyncio.create_task(self.detector.detect_sample(frame(2)))
        await self.wait_for(lambda: self.detector._samples.qsize() == 1)
        cancelled.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await cancelled
        self.model.release.set()
        await running
        await asyncio.sleep(0.05)
        self.assertNotIn(2, [value for value, _, _ in self.model.calls])

    async def test_queued_sample_owns_a_snapshot_of_the_frame(self):
        self.model.block = True
        running = asyncio.create_task(self.detector.detect_sample(frame(1)))
        await self.wait_for(self.model.entered.is_set)
        original = frame(2)
        queued = asyncio.create_task(self.detector.detect_sample(original))
        await self.wait_for(lambda: self.detector._samples.qsize() == 1)
        original[:] = 3
        self.model.release.set()
        await running
        self.assertEqual((await queued)[0], {"person": 2})

    async def test_sync_api_uses_worker_and_preserves_unavailable_contract(self):
        result = await asyncio.to_thread(self.detector.detect, frame(3))
        self.assertEqual(result[0], {"person": 3})
        self.assertEqual(await asyncio.to_thread(self.detector.measure, frame(2)), {"person": 2})
        self.assertEqual(len({call[1] for call in self.model.calls}), 1)
        await asyncio.to_thread(self.detector.stop)
        self.assertIsNone(await asyncio.to_thread(self.detector.detect, frame(1)))

    async def test_count_snapshot_matches_live_inference_without_tracking(self):
        self.source.value = 2
        await self.wait_for(lambda: (result := self.detector.count_snapshot()) is not None
                            and result[1] == {"person": 2})
        self.model.block = True
        self.source.value = 3
        await self.wait_for(self.model.entered.is_set)
        snapshot, counts = self.detector.count_snapshot()
        self.assertEqual(counts, {"person": 2})
        self.assertEqual(int(snapshot.frame[0, 0, 0]), 2)
        self.assertEqual(snapshot.captured_at, 100.0 + snapshot.frame_number)
        self.assertEqual((snapshot.kind, snapshot.label, snapshot.path), ("file", "test", "video.mp4"))
        self.assertEqual(snapshot.position, snapshot.frame_number / 24)
        self.assertEqual((snapshot.generation, snapshot.connection_generation), (1, 1))
        snapshot.frame[:] = 99
        self.assertEqual(int(self.detector.count_snapshot()[0].frame[0, 0, 0]), 2)
        self.model.release.set()
        await self.wait_for(lambda: (result := self.detector.count_snapshot()) is not None
                            and result[1] == {"person": 3})

    async def test_count_snapshot_rejects_stale_and_replaced_sources(self):
        await self.wait_for(lambda: self.detector.count_snapshot() is not None)
        self.assertEqual(self.detector.count_snapshot()[1], {})
        self.model.block = True
        running = asyncio.create_task(self.detector.detect_sample(frame(1)))
        await self.wait_for(self.model.entered.is_set)
        with self.detector._lock:
            stamp = self.detector._stamp
            self.detector._stamp = time.monotonic() - STALE_AFTER - 1
        self.assertIsNone(self.detector.count_snapshot())
        with self.detector._lock:
            self.detector._stamp = stamp
        self.source.connected = False
        self.assertIsNone(self.detector.count_snapshot())
        self.source.connected = True
        self.source.generation += 1
        self.assertIsNone(self.detector.count_snapshot())
        self.source.generation -= 1
        self.source.connection_generation += 1
        self.assertIsNone(self.detector.count_snapshot())
        self.model.release.set()
        await running


class StartupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.source = Source()
        self.source.connected = False
        self.entered = threading.Event()
        self.release = threading.Event()
        self.model = Model()
        with patch("app.detector.get_settings", return_value=Settings(_env_file=None)):
            self.detector = Detector(self.source)

    async def asyncTearDown(self):
        self.release.set()
        await asyncio.to_thread(self.detector.stop)

    async def wait_for(self, predicate):
        async def wait():
            while not predicate():
                await asyncio.sleep(0.005)
        await asyncio.wait_for(wait(), 3)

    async def test_disconnected_start_loads_for_queued_sample(self):
        def load():
            self.entered.set()
            self.release.wait(3)
            return self.model

        self.detector._load = load
        self.detector.start()
        sample = asyncio.create_task(self.detector.detect_sample(frame(2)))
        await self.wait_for(self.entered.is_set)
        self.assertFalse(sample.done())
        self.assertFalse(self.detector.ready)
        self.release.set()
        self.assertEqual((await asyncio.wait_for(sample, 3))[0], {"person": 2})
        self.assertTrue(self.detector.ready)

    async def test_load_failure_reaches_queued_and_new_samples(self):
        def load():
            self.entered.set()
            self.release.wait(3)
            raise ValueError("weights cannot be loaded")

        self.detector._load = load
        self.detector.start()
        first = asyncio.create_task(self.detector.detect_sample(frame(1)))
        await self.wait_for(self.entered.is_set)
        second = asyncio.create_task(self.detector.detect_sample(frame(2)))
        await self.wait_for(lambda: self.detector._samples.qsize() == 2)
        self.release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 3)
        self.assertTrue(all(isinstance(result, ValueError) and str(result) == "weights cannot be loaded"
                            for result in results))
        with self.assertRaisesRegex(ValueError, "weights cannot be loaded"):
            await self.detector.detect_sample(frame(3))


if __name__ == "__main__":
    unittest.main()
