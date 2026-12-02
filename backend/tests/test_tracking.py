import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from app.events import EventType
from services.tracking.bytetrack import ByteTrackConfig, ByteTrackTracker
from services.tracking.geometry import LineCrossingDetector, ZoneMonitor, point_in_polygon
from services.tracking.models import (
    CrossingDirection,
    CrossingKind,
    CrossingLine,
    Detection,
    TrackIdentity,
    TrackedObject,
    ZoneDefinition,
)
from services.tracking.occupancy import OccupancyEngine
from services.tracking.service import TrackingService, TrackingSessionError


UTC = timezone.utc
ACTIVATION = datetime(2026, 11, 28, tzinfo=UTC)
FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


class ModelAndGeometryTests(unittest.TestCase):
    def setUp(self):
        self.camera_id = uuid4()
        self.session_id = uuid4()
        self.identity = TrackIdentity(self.camera_id, self.session_id, 7)
        self.zone = ZoneDefinition(
            zone_id=uuid4(),
            name="Entry",
            polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
            loitering_seconds=10,
            crowd_threshold=2,
            restricted=True,
        )

    def test_track_records_normalize_utc_and_reject_invalid_identity_or_times(self):
        tracked = TrackedObject(
            self.identity,
            "person",
            0.9,
            (20, 20, 40, 60),
            1,
            datetime(2026, 11, 28, 5, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        )

        self.assertEqual(tracked.captured_at, ACTIVATION)
        self.assertEqual(tracked.normalized_center(100, 100), (0.3, 0.4))
        with self.assertRaisesRegex(ValueError, "positive"):
            TrackIdentity(self.camera_id, self.session_id, 0)
        with self.assertRaisesRegex(ValueError, "timezone"):
            TrackedObject(self.identity, "person", 0.9, (20, 20, 40, 60), 1, datetime(2026, 11, 28))

    def test_normalized_polygon_includes_edges_and_rejects_outside_points(self):
        self.assertTrue(point_in_polygon((0.1, 0.5), self.zone.polygon))
        self.assertTrue(point_in_polygon((0.5, 0.5), self.zone.polygon))
        self.assertFalse(point_in_polygon((0.05, 0.5), self.zone.polygon))

    def test_line_crossing_requires_finite_segment_and_tracks_enter_exit_direction(self):
        line = CrossingLine(
            uuid4(),
            self.zone.zone_id,
            (0.5, 0.2),
            (0.5, 0.8),
            CrossingDirection.NEGATIVE_TO_POSITIVE,
        )
        detector = LineCrossingDetector((line,))

        self.assertEqual(detector.observe(self.identity, (0.6, 0.5), ACTIVATION), ())
        entered = detector.observe(self.identity, (0.4, 0.5), ACTIVATION + timedelta(seconds=1))
        exited = detector.observe(self.identity, (0.6, 0.5), ACTIVATION + timedelta(seconds=2))

        self.assertEqual(entered[0].kind, CrossingKind.ENTERED)
        self.assertEqual(exited[0].kind, CrossingKind.EXITED)

        detector.end_track(self.identity)
        detector.observe(self.identity, (0.6, 0.05), ACTIVATION + timedelta(seconds=3))
        outside = detector.observe(self.identity, (0.4, 0.05), ACTIVATION + timedelta(seconds=4))
        self.assertEqual(outside, ())

    def test_zone_monitor_emits_restricted_loiter_and_crowd_edges_once(self):
        monitor = ZoneMonitor((self.zone,))
        first = TrackedObject(self.identity, "person", 0.9, (40, 40, 60, 60), 1, ACTIVATION)
        second_identity = TrackIdentity(self.camera_id, self.session_id, 8)
        second = TrackedObject(second_identity, "person", 0.9, (50, 40, 70, 60), 1, ACTIVATION)

        initial = monitor.update((first, second), 100, 100, ACTIVATION)
        after_loiter = monitor.update(
            (
                TrackedObject(first.identity, "person", 0.9, first.box, 2, ACTIVATION + timedelta(seconds=10)),
                TrackedObject(second.identity, "person", 0.9, second.box, 2, ACTIVATION + timedelta(seconds=10)),
            ),
            100,
            100,
            ACTIVATION + timedelta(seconds=10),
        )
        monitor.end_track(first.identity)
        monitor.end_track(second.identity)
        monitor.end_session()

        self.assertEqual([item.kind for item in initial].count("zone_violation"), 2)
        self.assertEqual([item.kind for item in initial].count("crowd_detected"), 1)
        self.assertEqual([item.kind for item in after_loiter].count("loitering"), 2)
        self.assertNotIn("crowd_detected", [item.kind for item in after_loiter])


class ByteTrackAdapterTests(unittest.TestCase):
    def test_ultralytics_tracker_keeps_person_identity_and_isolates_sessions(self):
        camera_id = uuid4()
        first_session = uuid4()
        second_session = uuid4()
        first = ByteTrackTracker(camera_id, first_session)
        second = ByteTrackTracker(camera_id, second_session)
        person = lambda x: Detection("person", 0.9, (x, 10, x + 20, 60))

        first.update((person(10),), FRAME, ACTIVATION)
        first_tracks, _, _ = first.update((person(12),), FRAME, ACTIVATION + timedelta(seconds=1))
        second.update((person(10),), FRAME, ACTIVATION)
        second_tracks, _, _ = second.update((person(12),), FRAME, ACTIVATION + timedelta(seconds=1))

        self.assertEqual(len(first_tracks), 1)
        self.assertEqual(first_tracks[0].identity.track_id, second_tracks[0].identity.track_id)
        self.assertNotEqual(first_tracks[0].identity, second_tracks[0].identity)
        self.assertEqual(first_tracks[0].identity.session_id, first_session)

    def test_tracker_configuration_rejects_invalid_thresholds(self):
        with self.assertRaisesRegex(ValueError, "low < high"):
            ByteTrackConfig(high_threshold=0.1, low_threshold=0.2)


class _TrackRepository:
    def __init__(self):
        self.upserts = []
        self.ends = []

    async def upsert_tracks(self, records):
        self.upserts.extend(records)

    async def end_tracks(self, camera_id, session_id, track_ids, ended_at):
        self.ends.append((camera_id, session_id, tuple(track_ids), ended_at))


class _OccupancyRepository:
    def __init__(self):
        self.snapshots = []

    async def persist_snapshots(self, snapshots):
        self.snapshots.extend(snapshots)


class _CameraSessionRepository:
    def __init__(self):
        self.started = []
        self.ended = []

    async def start_session(self, camera_id, session_id, started_at):
        self.started.append((camera_id, session_id, started_at))

    async def end_session(self, camera_id, session_id, ended_at):
        self.ended.append((camera_id, session_id, ended_at))


class _EventService:
    def __init__(self):
        self.events = []

    async def publish(self, event):
        self.events.append(event)


class _FakeTracker:
    def __init__(self, camera_id, session_id, config=None):
        self.camera_id = camera_id
        self.session_id = session_id
        self.frame_number = 0

    def update(self, detections, frame, captured_at):
        self.frame_number += 1
        positions = (0.6, 0.4, 0.6)
        if self.frame_number > len(positions):
            return (), (7,), self.frame_number
        center = positions[self.frame_number - 1] * frame.shape[1]
        tracked = TrackedObject(
            TrackIdentity(self.camera_id, self.session_id, 7),
            "person",
            0.9,
            (center - 5, 40, center + 5, 60),
            self.frame_number,
            captured_at,
        )
        ended = (7,) if self.frame_number == 3 else ()
        return (tracked,), ended, self.frame_number

    def reset(self):
        self.frame_number = 0


class TrackingServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tracks = _TrackRepository()
        self.occupancy = _OccupancyRepository()
        self.camera_sessions = _CameraSessionRepository()
        self.events = _EventService()
        self.service = TrackingService(
            self.tracks,
            self.occupancy,
            self.camera_sessions,
            self.events,
            ACTIVATION,
        )
        self.camera_id = uuid4()
        self.session_id = uuid4()
        self.zone = ZoneDefinition(uuid4(), "Gate", ((0, 0), (1, 0), (1, 1), (0, 1)))
        self.line = CrossingLine(uuid4(), self.zone.zone_id, (0.5, 0), (0.5, 1))

    async def test_frame_pipeline_persists_scoped_tracks_occupancy_and_events(self):
        with patch("services.tracking.service.ByteTrackTracker", _FakeTracker):
            baseline = await self.service.start_session(
                self.camera_id,
                self.session_id,
                (self.zone,),
                (self.line,),
                ACTIVATION,
            )
            first = await self.service.process_frame(
                self.camera_id, self.session_id, 1, FRAME, (), ACTIVATION + timedelta(seconds=1)
            )
            entered = await self.service.process_frame(
                self.camera_id, self.session_id, 2, FRAME, (), ACTIVATION + timedelta(seconds=2)
            )
            exited = await self.service.process_frame(
                self.camera_id, self.session_id, 3, FRAME, (), ACTIVATION + timedelta(seconds=3)
            )
            lost = await self.service.process_frame(
                self.camera_id, self.session_id, 4, FRAME, (), ACTIVATION + timedelta(seconds=4)
            )
            await self.service.end_session(
                self.camera_id,
                self.session_id,
                ACTIVATION + timedelta(seconds=5),
            )

        self.assertEqual(baseline[0].occupancy_count, 0)
        self.assertEqual([event.event_type for event in first.events], [EventType.PERSON_PRESENT])
        self.assertEqual([event.event_type for event in entered.events], [EventType.PERSON_ENTERED])
        self.assertEqual([event.event_type for event in exited.events], [EventType.PERSON_EXITED])
        self.assertEqual(first.occupancy_snapshots[0].occupancy_count, 1)
        self.assertEqual(entered.occupancy_snapshots[0].occupancy_count, 1)
        self.assertEqual(exited.occupancy_snapshots[0].occupancy_count, 1)
        self.assertEqual(exited.occupancy_snapshots[0].entries_count, 1)
        self.assertEqual(exited.occupancy_snapshots[0].exits_count, 1)
        self.assertEqual(lost.occupancy_snapshots[0].occupancy_count, 0)
        self.assertEqual(lost.frame.ended_track_ids, (7,))
        self.assertEqual(self.events.events, [*first.events, *entered.events, *exited.events])
        self.assertEqual(self.tracks.upserts[0].identity, TrackIdentity(self.camera_id, self.session_id, 7))
        self.assertEqual(self.tracks.ends[0][:3], (self.camera_id, self.session_id, (7,)))
        self.assertEqual(self.camera_sessions.started[0][:2], (self.camera_id, self.session_id))
        self.assertEqual(self.camera_sessions.ended[0][:2], (self.camera_id, self.session_id))
        self.assertEqual(self.service.active_sessions(), ())

    async def test_session_isolation_duplicate_frames_and_activation_boundary(self):
        other_session = uuid4()
        with patch("services.tracking.service.ByteTrackTracker", _FakeTracker):
            await self.service.start_session(self.camera_id, self.session_id, (), (), ACTIVATION)
            await self.service.start_session(self.camera_id, other_session, (), (), ACTIVATION)
            with self.assertRaisesRegex(TrackingSessionError, "activation time"):
                await self.service.start_session(
                    self.camera_id,
                    uuid4(),
                    (),
                    (),
                    ACTIVATION - timedelta(microseconds=1),
                )
            await self.service.process_frame(
                self.camera_id, self.session_id, 10, FRAME, (), ACTIVATION + timedelta(seconds=1)
            )
            with self.assertRaisesRegex(TrackingSessionError, "frame numbers"):
                await self.service.process_frame(
                    self.camera_id, self.session_id, 10, FRAME, (), ACTIVATION + timedelta(seconds=2)
                )

        self.assertEqual(len(self.service.active_sessions()), 2)
        self.assertEqual(len(self.occupancy.snapshots), 0)
        self.assertEqual(len(self.camera_sessions.started), 2)


if __name__ == "__main__":
    unittest.main()
