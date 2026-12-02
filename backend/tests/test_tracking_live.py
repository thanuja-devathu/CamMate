import asyncio
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import numpy as np

from app.config import Settings
from app.detector import Detector, TrackingObservation
from app.video import FrameSnapshot
from app.events import EventType
from repositories.in_memory_tracking import InMemoryTrackingRepositories
from repositories.interfaces import RepositoryError
from services.events.service import EventService
from services.tracking.bytetrack import ByteTrackConfig, ByteTrackTracker
from services.tracking.config import load_camera_tracking_configs
from services.tracking.models import Detection, TrackIdentity, TrackedObject
from services.tracking.runtime import LiveTrackingRunner
from services.tracking.service import TrackingService


UTC = timezone.utc
FRAME = np.zeros((100, 100, 3), dtype=np.uint8)
CAMERA_CONFIG = {
    "camera_1": {
        "entry_lines": [
            {"name": "entry", "direction": "in_to_out", "points": [0, 20, 100, 20]},
        ],
        "exit_lines": [
            {"name": "exit", "direction": "in_to_out", "points": [0, 80, 100, 80]},
        ],
        "zones": [
            {
                "name": "lobby",
                "type": "polygon",
                "points": [[0, 20], [100, 20], [100, 80], [0, 80]],
                "crowd_threshold": 10,
            },
        ],
    },
}


class _ScriptedTracker:
    scripts = []

    def __init__(self, camera_id, session_id, config=None):
        self.camera_id = camera_id
        self.session_id = session_id
        self.index = 0

    def update(self, detections, frame, captured_at):
        response = self.scripts[self.index]
        self.index += 1
        people, ended = response
        tracks = tuple(
            TrackedObject(
                identity=TrackIdentity(self.camera_id, self.session_id, track_id),
                label="person",
                confidence=0.9,
                box=(x - 5, y - 5, x + 5, y + 5),
                frame_number=self.index,
                captured_at=captured_at,
            )
            for track_id, x, y in people
        )
        return tracks, ended, self.index

    def reset(self):
        self.index = 0


class _NoopBroadcaster:
    async def broadcast(self, event):
        return None


class _FakeSource:
    def __init__(self):
        self.source_generation = 1
        self.connection_generation = 1
        self.connected = True
        self.active = True

    def status(self):
        return {
            "generation": self.source_generation,
            "connection_generation": self.connection_generation,
            "connected": self.connected,
            "active": self.active,
        }


class _FakeDetector:
    def __init__(self):
        self.observation = None

    def tracking_observation(self):
        return self.observation


class _FakeVideoSource:
    def __init__(self, frame):
        self.frame = frame
        self.connection_generation = 1

    def status(self):
        return {
            "connected": True,
            "generation": 4,
            "connection_generation": self.connection_generation,
        }

    def latest_with_metadata(self):
        return (3, self.frame, time.time(), 4, self.connection_generation)

    def chat_snapshot(self):
        return FrameSnapshot(self.frame.copy(), "file", "test", None, 0.0, time.time(), 4, 3,
                             self.connection_generation)


class _Array:
    def __init__(self, values):
        self._values = np.asarray(values)

    def tolist(self):
        return self._values.tolist()


class _Prediction:
    names = {0: "person"}

    def __init__(self):
        self.boxes = type(
            "Boxes",
            (),
            {
                "cls": _Array([0]),
                "conf": _Array([0.2]),
                "xyxy": _Array([[10, 10, 40, 80]]),
            },
        )()


class _Model:
    def __init__(self, detector):
        self.detector = detector
        self.confidences = []

    def predict(self, frame, conf=None, **kwargs):
        self.confidences.append(conf)
        self.detector._stop.set()
        return [_Prediction()]


class TrackingLivePipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_config = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False)
        self.addCleanup(Path(self.temp_config.name).unlink, missing_ok=True)
        import json

        json.dump(CAMERA_CONFIG, self.temp_config)
        self.temp_config.close()
        self.camera = load_camera_tracking_configs(Path(self.temp_config.name))["camera_1"]
        self.activation = datetime.now(UTC) - timedelta(minutes=1)

    def make_service(self, repositories):
        return TrackingService(
            repositories,
            repositories,
            repositories,
            EventService(repositories, _NoopBroadcaster()),
            self.activation,
        )

    async def test_single_track_enters_exits_and_occupancy_uses_active_track(self):
        repositories = InMemoryTrackingRepositories(self.activation)
        service = self.make_service(repositories)
        now = datetime.now(UTC)
        _ScriptedTracker.scripts = [
            (((11, 50, 10),), ()),
            (((11, 50, 30),), ()),
            (((11, 50, 60),), ()),
            (((11, 50, 90),), ()),
            ((), (11,)),
        ]
        zones, lines = self.camera.geometry(100, 100)

        with patch("services.tracking.service.ByteTrackTracker", _ScriptedTracker):
            await service.start_session(self.camera.camera_id, uuid4(), zones, lines, now)
            session_id = service.active_sessions()[0][1]
            frames = [
                await service.process_frame(
                    self.camera.camera_id,
                    session_id,
                    index,
                    FRAME,
                    (Detection("person", 0.9, (45, 5, 55, 15)),),
                    now + timedelta(seconds=index),
                )
                for index in range(1, 6)
            ]
            await service.end_session(self.camera.camera_id, session_id, now + timedelta(seconds=6))

        self.assertEqual([event.event_type for event in frames[0].events], [EventType.PERSON_PRESENT])
        self.assertEqual([event.event_type for event in frames[1].events], [EventType.PERSON_ENTERED])
        self.assertEqual([event.event_type for event in frames[3].events], [EventType.PERSON_EXITED])
        self.assertEqual(frames[0].occupancy_snapshots, ())
        self.assertEqual(frames[1].occupancy_snapshots[-1].occupancy_count, 1)
        self.assertEqual(frames[3].occupancy_snapshots[-1].occupancy_count, 0)
        self.assertEqual(frames[4].occupancy_snapshots, ())
        self.assertEqual(frames[1].occupancy_snapshots[-1].entries_count, 1)
        self.assertEqual(frames[3].occupancy_snapshots[-1].exits_count, 1)
        record = await repositories.get_track(TrackIdentity(self.camera.camera_id, session_id, 11))
        self.assertIsNotNone(record.ended_at)
        self.assertEqual(record.last_seen, now + timedelta(seconds=4))

    async def test_multiple_people_generate_one_event_per_crossing_and_consistent_counts(self):
        repositories = InMemoryTrackingRepositories(self.activation)
        service = self.make_service(repositories)
        now = datetime.now(UTC)
        _ScriptedTracker.scripts = [
            (((1, 25, 10), (2, 75, 10)), ()),
            (((1, 25, 30), (2, 75, 30)), ()),
            (((1, 25, 60), (2, 75, 60)), ()),
            (((1, 25, 90), (2, 75, 90)), ()),
            ((), (1, 2)),
        ]
        zones, lines = self.camera.geometry(100, 100)

        with patch("services.tracking.service.ByteTrackTracker", _ScriptedTracker):
            await service.start_session(self.camera.camera_id, uuid4(), zones, lines, now)
            session_id = service.active_sessions()[0][1]
            frames = [
                await service.process_frame(
                    self.camera.camera_id,
                    session_id,
                    index,
                    FRAME,
                    (),
                    now + timedelta(seconds=index),
                )
                for index in range(1, 6)
            ]

        self.assertEqual(len(frames[0].events), 2)
        self.assertTrue(all(event.event_type is EventType.PERSON_PRESENT for event in frames[0].events))
        self.assertEqual(len(frames[1].events), 2)
        self.assertTrue(all(event.event_type is EventType.PERSON_ENTERED for event in frames[1].events))
        self.assertEqual(frames[1].occupancy_snapshots[-1].occupancy_count, 2)
        self.assertEqual(frames[1].occupancy_snapshots[-1].entries_count, 2)
        self.assertEqual(len(frames[3].events), 2)
        self.assertTrue(all(event.event_type is EventType.PERSON_EXITED for event in frames[3].events))
        self.assertEqual(frames[3].occupancy_snapshots[-1].occupancy_count, 0)
        self.assertEqual(frames[3].occupancy_snapshots[-1].exits_count, 2)
        self.assertEqual(frames[4].occupancy_snapshots, ())

    async def test_byte_track_reidentifies_after_short_occlusion(self):
        tracker = ByteTrackTracker(uuid4(), uuid4(), ByteTrackConfig(track_buffer=5))
        person = Detection("person", 0.9, (20, 10, 40, 80))
        first, _, _ = tracker.update((person,), FRAME, datetime.now(UTC))
        missing, _, _ = tracker.update((), FRAME, datetime.now(UTC) + timedelta(seconds=1))
        returned, ended, _ = tracker.update(
            (Detection("person", 0.88, (22, 10, 42, 80)),),
            FRAME,
            datetime.now(UTC) + timedelta(seconds=2),
        )

        self.assertEqual(len(first), 1)
        self.assertEqual(missing, ())
        self.assertEqual(len(returned), 1)
        self.assertEqual(returned[0].identity.track_id, first[0].identity.track_id)
        self.assertEqual(ended, ())

    async def test_reconnect_closes_session_without_fabricated_entry_or_exit(self):
        repositories = InMemoryTrackingRepositories(self.activation)
        service = self.make_service(repositories)
        source = _FakeSource()
        detector = _FakeDetector()
        runner = LiveTrackingRunner(source, detector, service, self.camera)
        now = datetime.now(UTC)
        _ScriptedTracker.scripts = [(((9, 50, 30),), ()), (((9, 50, 30),), ())]

        def observation(frame_number, connection_generation, captured_at):
            return TrackingObservation(
                source_generation=source.source_generation,
                connection_generation=connection_generation,
                source_frame_number=frame_number,
                captured_at=captured_at,
                frame=FRAME,
                detections=(Detection("person", 0.9, (45, 5, 55, 15)),),
            )

        with patch("services.tracking.service.ByteTrackTracker", _ScriptedTracker):
            detector.observation = observation(1, 1, now)
            await runner._poll()
            first_session = runner.status()["session_id"]
            source.connection_generation = 2
            detector.observation = observation(1, 2, now + timedelta(seconds=1))
            await runner._poll()

        self.assertNotEqual(first_session, runner.status()["session_id"])
        self.assertEqual(len(repositories._sessions), 2)
        sessions = list(repositories._sessions.values())
        self.assertIsNotNone(sessions[0][1])
        self.assertIsNone(sessions[1][1])
        active_session_id = next(session_id for (_, session_id), (_, ended) in repositories._sessions.items() if ended is None)
        active_track = await repositories.get_track(TrackIdentity(self.camera.camera_id, active_session_id, 9))
        self.assertIsNotNone(active_track)
        current_occupancy = await repositories.current_snapshots(self.camera.camera_id)
        self.assertEqual(len(current_occupancy), 1)
        occupancy_history = [
            (snapshot.session_id, snapshot.occupancy_count)
            for snapshot in repositories._occupancy.values()
        ]
        self.assertEqual(current_occupancy[0].occupancy_count, 1, occupancy_history)
        generated = [event.event_type for event in repositories._events.values()]
        self.assertEqual(generated.count(EventType.PERSON_PRESENT), 2)
        self.assertNotIn(EventType.PERSON_ENTERED, generated)
        self.assertNotIn(EventType.PERSON_EXITED, generated)

    async def test_runner_retries_transient_repository_errors(self):
        repositories = InMemoryTrackingRepositories(self.activation)
        runner = LiveTrackingRunner(_FakeSource(), _FakeDetector(), self.make_service(repositories), self.camera)
        runner._poll = AsyncMock(side_effect=[RepositoryError("temporarily unavailable"), None, asyncio.CancelledError()])
        with patch("services.tracking.runtime.asyncio.sleep", new_callable=AsyncMock):
            with self.assertRaises(asyncio.CancelledError):
                await runner.run()
        self.assertEqual(runner._poll.await_count, 3)
        self.assertEqual(runner.status()["state"], "waiting")

    async def test_session_start_retry_reuses_id_after_uncertain_write(self):
        source = _FakeSource()
        detector = _FakeDetector()
        now = datetime.now(UTC)
        detector.observation = TrackingObservation(
            source_generation=1, connection_generation=1, source_frame_number=1,
            captured_at=now, frame=FRAME, detections=(),
        )
        service = AsyncMock(spec=TrackingService)
        service.start_session.side_effect = [RepositoryError("connection lost"), None]
        runner = LiveTrackingRunner(source, detector, service, self.camera)
        with self.assertRaisesRegex(RepositoryError, "connection lost"):
            await runner._poll()
        await runner._poll()
        first, second = service.start_session.await_args_list
        self.assertEqual(first.args[1], second.args[1])
        self.assertEqual(first.args[4], second.args[4])

    async def test_camera_is_registered_before_each_session_start(self):
        detector = _FakeDetector()
        detector.observation = TrackingObservation(
            source_generation=1, connection_generation=1, source_frame_number=1,
            captured_at=datetime.now(UTC), frame=FRAME, detections=(),
        )
        order = []
        registry = AsyncMock()
        registry.register_camera.side_effect = lambda *args: order.append("register")
        service = AsyncMock(spec=TrackingService)
        service.start_session.side_effect = lambda *args: order.append("start")
        runner = LiveTrackingRunner(_FakeSource(), detector, service, self.camera, camera_registry=registry)
        await runner._poll()
        self.assertEqual(order, ["register", "start"])
        camera_id, name, zones, lines = registry.register_camera.await_args.args
        self.assertEqual((camera_id, name), (self.camera.camera_id, "camera_1"))
        self.assertEqual(len(zones), 1)
        self.assertEqual(len(lines), 2)

    async def test_failed_registration_prevents_the_session_and_is_retried(self):
        detector = _FakeDetector()
        detector.observation = TrackingObservation(
            source_generation=1, connection_generation=1, source_frame_number=1,
            captured_at=datetime.now(UTC), frame=FRAME, detections=(),
        )
        registry = AsyncMock()
        registry.register_camera.side_effect = [RepositoryError("database unavailable"), None]
        service = AsyncMock(spec=TrackingService)
        runner = LiveTrackingRunner(_FakeSource(), detector, service, self.camera, camera_registry=registry)
        with self.assertRaisesRegex(RepositoryError, "database unavailable"):
            await runner._poll()
        service.start_session.assert_not_awaited()
        await runner._poll()
        service.start_session.assert_awaited_once()

    async def test_disconnected_source_closes_uncertain_pending_session(self):
        source = _FakeSource()
        detector = _FakeDetector()
        detector.observation = TrackingObservation(
            source_generation=1, connection_generation=1, source_frame_number=1,
            captured_at=datetime.now(UTC), frame=FRAME, detections=(),
        )
        service = AsyncMock(spec=TrackingService)
        service.start_session.side_effect = RepositoryError("connection lost")
        runner = LiveTrackingRunner(source, detector, service, self.camera)
        with self.assertRaises(RepositoryError):
            await runner._poll()
        pending = service.start_session.await_args.args[1]
        source.active = False
        await runner._poll()
        service.abandon_pending.assert_awaited_once_with(self.camera.camera_id, pending)

    async def test_sample_status_and_terminal_status_disclose_partial_coverage(self):
        repositories = InMemoryTrackingRepositories(self.activation)
        service = self.make_service(repositories)
        source, detector = _FakeSource(), _FakeDetector()
        statuses = AsyncMock()
        runner = LiveTrackingRunner(
            source, detector, service, self.camera,
            analysis_repository=statuses, person_model="test-model",
        )
        detector.observation = TrackingObservation(
            source_generation=1, connection_generation=1, source_frame_number=1,
            captured_at=datetime.now(UTC), frame=FRAME,
            detections=(Detection("person", 0.9, (45, 5, 55, 15)),),
        )
        _ScriptedTracker.scripts = [(((9, 50, 30),), ())]
        with patch("services.tracking.service.ByteTrackTracker", _ScriptedTracker):
            await runner._poll()
            source.active = False
            await runner._poll()
        records = [call.args[0] for call in statuses.persist.await_args_list]
        self.assertEqual([(r.component, r.status) for r in records], [
            ("person_detection", "PARTIAL_COVERAGE"),
            ("tracking", "PARTIAL_COVERAGE"),
            ("person_detection", "COMPLETED_POSITIVE"),
            ("tracking", "COMPLETED_POSITIVE"),
            ("person_detection", "PARTIAL_COVERAGE"),
            ("tracking", "PARTIAL_COVERAGE"),
        ])
        self.assertTrue(all(r.metadata["state"] == "started" for r in records[:2]))
        self.assertTrue(all(r.metadata["coverage"] == "sampled_frame" for r in records[2:4]))
        self.assertTrue(all(r.metadata["terminal"] for r in records[4:]))

    async def test_shutdown_marks_active_tracking_analysis_interrupted(self):
        repositories = InMemoryTrackingRepositories(self.activation)
        service = self.make_service(repositories)
        source, detector = _FakeSource(), _FakeDetector()
        statuses = AsyncMock()
        runner = LiveTrackingRunner(source, detector, service, self.camera, analysis_repository=statuses)
        detector.observation = TrackingObservation(
            source_generation=1, connection_generation=1, source_frame_number=1,
            captured_at=datetime.now(UTC), frame=FRAME, detections=(),
        )
        _ScriptedTracker.scripts = [((), ())]
        with patch("services.tracking.service.ByteTrackTracker", _ScriptedTracker):
            await runner._poll()
            await runner._finish_session(datetime.now(UTC), interrupted=True)
        terminal = [call.args[0] for call in statuses.persist.await_args_list
                    if call.args[0].metadata.get("terminal")]
        self.assertEqual([(record.component, record.status) for record in terminal], [
            ("person_detection", "INTERRUPTED"), ("tracking", "INTERRUPTED"),
        ])

    async def test_detector_preserves_v1_confidence_cutoff_but_supplies_bytetrack_low_scores(self):
        source = _FakeVideoSource(FRAME)
        settings = Settings(
            _env_file=None,
            v2_tracking_enabled=True,
            v2_activation_time=self.activation,
            v2_tracking_zone_config=Path(self.temp_config.name),
            yolo_conf=0.35,
            v2_tracking_low_confidence=0.1,
        )
        with patch("app.detector.get_settings", return_value=settings):
            detector = Detector(source)
        model = _Model(detector)
        detector._load = lambda: model

        detector._run()
        observation = detector.tracking_observation()

        self.assertEqual(model.confidences, [0.1])
        self.assertEqual(detector._dets, [])
        self.assertEqual(len(observation.detections), 1)
        self.assertEqual(observation.detections[0].confidence, 0.2)


if __name__ == "__main__":
    unittest.main()
