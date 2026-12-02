import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from app.events import EventEnvelope, EventType
from repositories.in_memory_tracking import InMemoryTrackingRepositories
from repositories.interfaces import (
    AlertQuery,
    EventQuery,
    OccupancyQuery,
    OccupancyTrendQuery,
    SummaryQuery,
    TrackingFrameWrite,
)
from repositories.interfaces import RepositoryError
from services.history.models import AlertRecord, SummaryRecord
from services.history.retention import RetentionService
from services.events.service import EventService
from services.tracking.models import (
    OccupancySnapshot,
    TrackIdentity,
    TrackRecord,
    TrackedObject,
)
from services.tracking.service import TrackingService


UTC = timezone.utc
ACTIVATION = datetime(2026, 11, 28, tzinfo=UTC)


def event(camera_id, session_id, event_time, *, event_id=None, event_type=EventType.PERSON_PRESENT):
    return EventEnvelope(
        event_id=event_id or uuid4(),
        event_type=event_type,
        camera_id=camera_id,
        session_id=session_id,
        event_time=event_time,
        created_at=event_time + timedelta(milliseconds=1),
        metadata={"source": "test"},
        track_id=1,
    )


def snapshot(camera_id, session_id, zone_id, event_time, count):
    return OccupancySnapshot(
        uuid4(),
        camera_id,
        session_id,
        zone_id,
        event_time,
        event_time + timedelta(milliseconds=1),
        count,
        count,
        0,
    )


def summary(camera_id, start_time, *, summary_id=None, text="Summary"):
    return SummaryRecord(
        summary_id=summary_id or uuid4(),
        camera_id=camera_id,
        period_type="hourly",
        start_time=start_time,
        end_time=start_time + timedelta(hours=1),
        summary_text=text,
        generated_at=start_time + timedelta(hours=1),
    )


class HistoricalStorageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.repositories = InMemoryTrackingRepositories(ACTIVATION)
        self.camera_id = uuid4()
        self.session_id = uuid4()
        self.zone_id = uuid4()
        await self.repositories.start_session(self.camera_id, self.session_id, ACTIVATION)

    async def test_occupancy_trends_choose_latest_snapshot_per_utc_bucket(self):
        at_5m = ACTIVATION + timedelta(minutes=5)
        at_10m = ACTIVATION + timedelta(minutes=10)
        at_20m = ACTIVATION + timedelta(minutes=20)
        await self.repositories.persist_snapshots(
            (
                snapshot(self.camera_id, self.session_id, self.zone_id, at_5m, 1),
                snapshot(self.camera_id, self.session_id, self.zone_id, at_10m, 2),
                snapshot(self.camera_id, self.session_id, self.zone_id, at_20m, 3),
            )
        )

        points = await self.repositories.query_trends(
            OccupancyTrendQuery(
                start_time=ACTIVATION,
                end_time=at_20m,
                camera_id=self.camera_id,
                bucket_minutes=15,
            )
        )

        self.assertEqual(len(points), 2)
        self.assertEqual(points[0].sampled_at, at_20m)
        self.assertEqual(points[0].occupancy_count, 3)
        self.assertEqual(points[1].sampled_at, at_10m)
        self.assertEqual(points[1].occupancy_count, 2)

    async def test_summary_writes_are_idempotent_and_activation_bounded(self):
        generated = ACTIVATION + timedelta(hours=1)
        record = summary(self.camera_id, ACTIVATION, text="One person entered.")
        await self.repositories.persist_summary(record)
        await self.repositories.persist_summary(
            summary(self.camera_id, ACTIVATION, text=record.summary_text)
        )

        queried = await self.repositories.query_summaries(
            SummaryQuery("hourly", ACTIVATION, generated, camera_id=self.camera_id)
        )
        self.assertEqual(len(queried), 1)
        self.assertEqual(queried[0].summary_text, record.summary_text)
        with self.assertRaisesRegex(RepositoryError, "different summary"):
            await self.repositories.persist_summary(
                summary(self.camera_id, ACTIVATION, text="Conflicting summary")
            )
        with self.assertRaisesRegex(RepositoryError, "activation time"):
            await self.repositories.persist_summary(
                summary(self.camera_id, ACTIVATION - timedelta(seconds=1))
            )

    async def test_alert_history_is_activation_bounded_and_resolvable(self):
        at = ACTIVATION + timedelta(minutes=2)
        source_event = event(self.camera_id, self.session_id, at)
        await self.repositories.persist(source_event)
        record = AlertRecord(
            alert_id=uuid4(),
            event_time=at,
            created_at=at,
            resolved_at=None,
            rule_id=None,
            event_id=source_event.event_id,
            event_event_time=at,
            status="open",
        )
        await self.repositories.persist_alert(record)

        alerts = await self.repositories.query_alerts(
            AlertQuery(camera_id=self.camera_id, status="open", start_time=ACTIVATION)
        )
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].camera_id, self.camera_id)
        self.assertTrue(await self.repositories.resolve_alert(record.alert_id, at + timedelta(seconds=1)))
        self.assertEqual(
            (await self.repositories.query_alerts(AlertQuery(status="resolved")))[0].status,
            "resolved",
        )
        with self.assertRaisesRegex(RepositoryError, "persisted event"):
            await self.repositories.persist_alert(
                AlertRecord(
                    alert_id=uuid4(),
                    event_time=at,
                    created_at=at,
                    resolved_at=None,
                    rule_id=None,
                    event_id=uuid4(),
                    event_event_time=at,
                    status="open",
                )
            )

    async def test_tracking_frame_persistence_is_atomic_idempotent_and_conflict_checked(self):
        at = ACTIVATION + timedelta(seconds=1)
        original_event = event(self.camera_id, self.session_id, at)
        await self.repositories.persist(original_event)
        identity = TrackIdentity(self.camera_id, self.session_id, 1)
        track = TrackRecord(identity, at, at)
        occupancy = snapshot(self.camera_id, self.session_id, self.zone_id, at, 1)
        conflicting_event = event(
            self.camera_id,
            self.session_id,
            at,
            event_id=original_event.event_id,
            event_type=EventType.PERSON_ENTERED,
        )
        write = TrackingFrameWrite(
            camera_id=self.camera_id,
            session_id=self.session_id,
            source_frame_number=1,
            event_time=at,
            tracks=(track,),
            ended_track_ids=(),
            occupancy_snapshots=(occupancy,),
            events=(conflicting_event,),
        )

        with self.assertRaisesRegex(RepositoryError, "different event data"):
            await self.repositories.persist_frame(write)
        self.assertEqual(await self.repositories.get_track(identity), None)
        self.assertEqual(
            await self.repositories.query_snapshots(OccupancyQuery(camera_id=self.camera_id)),
            [],
        )

        valid_write = TrackingFrameWrite(
            camera_id=self.camera_id,
            session_id=self.session_id,
            source_frame_number=1,
            event_time=at,
            tracks=(track,),
            ended_track_ids=(),
            occupancy_snapshots=(occupancy,),
            events=(),
        )
        await self.repositories.persist_frame(valid_write)
        await self.repositories.persist_frame(valid_write)
        self.assertIsNotNone(await self.repositories.get_track(identity))
        self.assertEqual(
            len(await self.repositories.query_snapshots(OccupancyQuery(camera_id=self.camera_id))),
            1,
        )
        with self.assertRaisesRegex(RepositoryError, "replayed with different"):
            await self.repositories.persist_frame(
                TrackingFrameWrite(
                    camera_id=self.camera_id,
                    session_id=self.session_id,
                    source_frame_number=1,
                    event_time=at,
                    tracks=(track,),
                    ended_track_ids=(),
                    occupancy_snapshots=(snapshot(self.camera_id, self.session_id, self.zone_id, at, 2),),
                    events=(),
                )
            )

    async def test_retention_dry_run_and_delete_are_activation_safe_and_preserve_active_tracks(self):
        old_time = ACTIVATION + timedelta(days=1)
        recent_time = ACTIVATION + timedelta(days=29)
        old_event = event(self.camera_id, self.session_id, old_time)
        recent_event = event(self.camera_id, self.session_id, recent_time)
        await self.repositories.persist(old_event)
        await self.repositories.persist(recent_event)
        await self.repositories.persist_alert(
            AlertRecord(
                alert_id=uuid4(),
                event_time=recent_time,
                created_at=recent_time,
                resolved_at=None,
                rule_id=None,
                event_id=old_event.event_id,
                event_event_time=old_time,
                status="open",
            )
        )
        await self.repositories.persist_snapshots(
            (
                snapshot(self.camera_id, self.session_id, self.zone_id, old_time, 1),
                snapshot(self.camera_id, self.session_id, self.zone_id, recent_time, 2),
            )
        )
        old_identity = TrackIdentity(self.camera_id, self.session_id, 21)
        active_identity = TrackIdentity(self.camera_id, self.session_id, 22)
        await self.repositories.upsert_tracks(
            (
                TrackRecord(old_identity, old_time, old_time, old_time + timedelta(seconds=1)),
                TrackRecord(active_identity, recent_time, recent_time),
            )
        )
        await self.repositories.persist_summary(summary(self.camera_id, old_time))
        await self.repositories.persist_summary(summary(self.camera_id, recent_time))
        retention = RetentionService(
            self.repositories,
            ACTIVATION,
            event_retention_days=7,
            snapshot_retention_days=7,
            track_retention_days=7,
            summary_retention_days=7,
        )
        now = ACTIVATION + timedelta(days=30)

        preview = await retention.run(now, dry_run=True)
        self.assertTrue(preview.dry_run)
        self.assertGreater(preview.affected_rows["events"], 0)
        self.assertEqual(len(await self.repositories.query(EventQuery(start_time=ACTIVATION))), 2)
        result = await retention.run(now, dry_run=False)
        self.assertFalse(result.dry_run)
        self.assertEqual(result.affected_rows["events"], 1)
        self.assertEqual(result.affected_rows["alerts"], 1)
        self.assertEqual(result.affected_rows["occupancy_snapshots"], 1)
        self.assertEqual(result.affected_rows["tracks"], 1)
        self.assertEqual(result.affected_rows["summaries"], 1)
        self.assertIsNone(await self.repositories.get_track(old_identity))
        self.assertIsNotNone(await self.repositories.get_track(active_identity))
        self.assertEqual(len(await self.repositories.query(EventQuery(start_time=ACTIVATION))), 1)

    async def test_retention_cutoff_is_exclusive_and_activation_is_the_lower_bound(self):
        cutoff = ACTIVATION + timedelta(days=7)
        at_activation = event(self.camera_id, self.session_id, ACTIVATION)
        just_before_cutoff = event(
            self.camera_id,
            self.session_id,
            cutoff - timedelta(microseconds=1),
        )
        exactly_at_cutoff = event(self.camera_id, self.session_id, cutoff)
        await self.repositories.persist(at_activation)
        await self.repositories.persist(just_before_cutoff)
        await self.repositories.persist(exactly_at_cutoff)
        retention = RetentionService(
            self.repositories,
            ACTIVATION,
            event_retention_days=7,
            snapshot_retention_days=7,
            track_retention_days=30,
            summary_retention_days=365,
        )

        result = await retention.run(ACTIVATION + timedelta(days=14), dry_run=False)
        remaining = await self.repositories.query(EventQuery(start_time=ACTIVATION))

        self.assertEqual(result.affected_rows["events"], 2)
        self.assertEqual([item.event_id for item in remaining], [exactly_at_cutoff.event_id])

    async def test_tracking_service_retries_failed_atomic_frame_without_reprocessing(self):
        class FailOnceRepository(InMemoryTrackingRepositories):
            def __init__(self):
                super().__init__(ACTIVATION)
                self.fail_once = True

            async def persist_frame(self, frame):
                if self.fail_once:
                    self.fail_once = False
                    raise RepositoryError("simulated temporary persistence error")
                await super().persist_frame(frame)

        class Broadcaster:
            def __init__(self):
                self.events = []

            async def broadcast(self, event_data):
                self.events.append(event_data)

        class Tracker:
            def __init__(self, camera_id, session_id, config=None):
                self.identity = TrackIdentity(camera_id, session_id, 1)

            def update(self, detections, frame, captured_at):
                return (
                    (TrackedObject(self.identity, "person", 0.9, (1, 1, 9, 9), 1, captured_at),),
                    (),
                    1,
                )

        repositories = FailOnceRepository()
        broadcaster = Broadcaster()
        camera_id, session_id = uuid4(), uuid4()
        tracking = TrackingService(
            repositories,
            repositories,
            repositories,
            EventService(repositories, broadcaster),
            ACTIVATION,
            frame_repository=repositories,
        )
        captured_at = ACTIVATION + timedelta(seconds=1)
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with patch("services.tracking.service.ByteTrackTracker", Tracker):
            await tracking.start_session(camera_id, session_id, (), (), ACTIVATION)
            with self.assertRaisesRegex(RepositoryError, "temporary persistence"):
                await tracking.process_frame(camera_id, session_id, 1, frame, (), captured_at)
            result = await tracking.process_frame(camera_id, session_id, 1, frame, (), captured_at)
            replay = await tracking.process_frame(camera_id, session_id, 1, frame, (), captured_at)

        self.assertIs(result, replay)
        self.assertEqual(len(broadcaster.events), 1)
        self.assertEqual(
            len(await repositories.query(EventQuery(camera_id=camera_id, session_id=session_id))),
            1,
        )
        self.assertIsNotNone(
            await repositories.get_track(TrackIdentity(camera_id, session_id, 1))
        )

    async def test_newer_frame_commits_failed_pending_frame_first(self):
        class FailOnceRepository(InMemoryTrackingRepositories):
            def __init__(self):
                super().__init__(ACTIVATION)
                self.attempted = []

            async def persist_frame(self, frame):
                self.attempted.append(frame.source_frame_number)
                if len(self.attempted) == 1:
                    raise RepositoryError("temporary storage failure")
                await super().persist_frame(frame)

        class Tracker:
            def __init__(self, camera_id, session_id, config=None):
                self.identity = TrackIdentity(camera_id, session_id, 1)

            def update(self, detections, frame, captured_at):
                return ((
                    TrackedObject(self.identity, "person", 0.9, (1, 1, 9, 9), 1, captured_at),
                ), (), 1)

        class Broadcaster:
            async def broadcast(self, event_data):
                pass

        repositories = FailOnceRepository()
        camera_id, session_id = uuid4(), uuid4()
        tracking = TrackingService(
            repositories, repositories, repositories, EventService(repositories, Broadcaster()),
            ACTIVATION, frame_repository=repositories,
        )
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with patch("services.tracking.service.ByteTrackTracker", Tracker):
            await tracking.start_session(camera_id, session_id, (), (), ACTIVATION)
            with self.assertRaises(RepositoryError):
                await tracking.process_frame(
                    camera_id, session_id, 1, frame, (), ACTIVATION + timedelta(seconds=1)
                )
            await tracking.process_frame(
                camera_id, session_id, 2, frame, (), ACTIVATION + timedelta(seconds=2)
            )
        self.assertEqual(repositories.attempted, [1, 1, 2])
        self.assertEqual(len(await repositories.query(EventQuery(camera_id=camera_id))), 1)


if __name__ == "__main__":
    unittest.main()
