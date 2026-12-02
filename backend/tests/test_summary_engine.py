import asyncio
import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx

from app.ollama_client import OllamaError
from app.events import EventEnvelope, EventType
from repositories.in_memory_tracking import InMemoryTrackingRepositories
from repositories.interfaces import RepositoryError
from services.events.service import EventService
from services.history.chat import HistoricalChatService
from services.history.models import AlertRecord, SummaryRecord
from services.history.analysis_status import AnalysisStatus
from services.history.summary import (
    DeterministicSummaryTextGenerator,
    OllamaSummaryTextGenerator,
    SummaryGenerationError,
    SummaryScheduler,
    SummaryService,
)
from services.tracking.models import OccupancySnapshot, TrackIdentity, TrackRecord


UTC = timezone.utc
ACTIVATION = datetime(2026, 11, 28, tzinfo=UTC)


class _Broadcaster:
    def __init__(self):
        self.events = []

    async def broadcast(self, event):
        self.events.append(event)


class _TextGenerator:
    def __init__(self):
        self.facts = []

    async def generate(self, facts):
        self.facts.append(facts)
        return "One person entered and occupancy peaked at two."


def _event(camera_id, session_id, event_type, event_time, track_id=9):
    return EventEnvelope(
        event_id=uuid4(),
        event_type=event_type,
        camera_id=camera_id,
        session_id=session_id,
        event_time=event_time,
        created_at=event_time + timedelta(seconds=1),
        track_id=track_id,
        metadata={"source": "summary-test"},
    )


class SummaryEngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.repositories = InMemoryTrackingRepositories(ACTIVATION)
        self.broadcaster = _Broadcaster()
        self.event_service = EventService(self.repositories, self.broadcaster)
        self.generator = _TextGenerator()
        self.camera_id = uuid4()
        self.session_id = uuid4()
        self.zone_id = uuid4()
        await self.repositories.start_session(self.camera_id, self.session_id, ACTIVATION)
        self.service = SummaryService(
            self.repositories,
            self.repositories,
            self.repositories,
            self.repositories,
            self.repositories,
            self.event_service,
            self.generator,
            ACTIVATION,
        )

    async def test_summary_collects_sampled_analysis_status_without_claiming_full_coverage(self):
        repository = AsyncMock()
        repository.query.return_value = [AnalysisStatus.make(
            self.camera_id, self.session_id, "weapon_analysis", "test",
            status="TIMEOUT", started_at=ACTIVATION, completed_at=ACTIVATION,
            frames_attempted=1, frames_processed=0, metadata={"coverage": "sampled_frame"},
        )]
        self.service._analysis = repository
        facts, _ = await self.service._collect_facts(
            ACTIVATION, ACTIVATION + timedelta(hours=1), self.camera_id,
        )
        self.assertEqual(facts["analysis_status"][0]["status"], "TIMEOUT")
        text = await DeterministicSummaryTextGenerator().generate(facts)
        self.assertIn("do not establish complete temporal coverage", text)
        self.assertIn("weapon_analysis: TIMEOUT", text)

    async def test_summary_generator_failure_is_recorded_for_the_session(self):
        repository = AsyncMock()
        repository.query.return_value = [AnalysisStatus.make(
            self.camera_id, self.session_id, "weapon_analysis", "test",
            status="TIMEOUT", started_at=ACTIVATION, completed_at=ACTIVATION,
        )]
        self.service._analysis = repository
        self.service._generator = AsyncMock()
        self.service._generator.generate.side_effect = SummaryGenerationError("failure")
        with self.assertRaises(SummaryGenerationError):
            await self.service.generate_period(
                "hourly", ACTIVATION, ACTIVATION + timedelta(hours=1),
                self.camera_id, ACTIVATION + timedelta(hours=1),
            )
        failure = repository.persist.await_args.args[0]
        self.assertEqual((failure.component, failure.status, failure.session_id),
                         ("summary_generation", "FAILED", self.session_id))
        started = repository.persist.await_args_list[0].args[0]
        self.assertEqual(started.metadata["state"], "started")
        self.assertEqual(started.metadata["run_id"], failure.metadata["run_id"])

    async def test_cancelled_summary_records_interrupted_not_negative(self):
        repository = AsyncMock()
        repository.query.return_value = [AnalysisStatus.make(
            self.camera_id, self.session_id, "weapon_analysis", "test",
            status="TIMEOUT", started_at=ACTIVATION, completed_at=ACTIVATION,
        )]
        self.service._analysis = repository
        self.service._generator = AsyncMock()
        self.service._generator.generate.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.service.generate_period(
                "hourly", ACTIVATION, ACTIVATION + timedelta(hours=1),
                self.camera_id, ACTIVATION + timedelta(hours=1),
            )
        self.assertEqual(repository.persist.await_args.args[0].status, "INTERRUPTED")

    async def test_cancellation_during_started_write_records_interrupted(self):
        repository = AsyncMock()
        repository.query.return_value = [AnalysisStatus.make(
            self.camera_id, self.session_id, "weapon_analysis", "test",
            status="TIMEOUT", started_at=ACTIVATION, completed_at=ACTIVATION,
        )]
        reached_start = asyncio.Event()

        async def persist(record):
            if record.metadata.get("state") == "started":
                reached_start.set()
                await asyncio.Event().wait()

        repository.persist.side_effect = persist
        self.service._analysis = repository
        task = asyncio.create_task(self.service.generate_period(
            "hourly", ACTIVATION, ACTIVATION + timedelta(hours=1),
            self.camera_id, ACTIVATION + timedelta(hours=1),
        ))
        await reached_start.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(repository.persist.await_args.args[0].status, "INTERRUPTED")

    async def test_cancellation_waits_for_inflight_summary_commit(self):
        repository = AsyncMock()
        repository.query.return_value = [AnalysisStatus.make(
            self.camera_id, self.session_id, "weapon_analysis", "test",
            status="TIMEOUT", started_at=ACTIVATION, completed_at=ACTIVATION,
        )]
        self.service._analysis = repository
        commit_started = asyncio.Event()
        release_commit = asyncio.Event()

        async def commit(*args):
            commit_started.set()
            await release_commit.wait()
            return True

        self.service._summaries.persist_summary = AsyncMock(side_effect=commit)
        task = asyncio.create_task(self.service.generate_period(
            "hourly", ACTIVATION, ACTIVATION + timedelta(hours=1),
            self.camera_id, ACTIVATION + timedelta(hours=1),
        ))
        await commit_started.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        release_commit.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        statuses = self.service._summaries.persist_summary.await_args.args[2]
        self.assertEqual(statuses[0].status, "COMPLETED_POSITIVE")

    async def test_summary_timeout_is_recorded_as_timeout(self):
        repository = AsyncMock()
        repository.query.return_value = [AnalysisStatus.make(
            self.camera_id, self.session_id, "weapon_analysis", "test",
            status="TIMEOUT", started_at=ACTIVATION, completed_at=ACTIVATION,
        )]
        self.service._analysis = repository
        self.service._generator = AsyncMock()
        failure = OllamaError("timeout")
        failure.__cause__ = httpx.ReadTimeout("timeout")
        self.service._generator.generate.side_effect = failure
        with self.assertRaises(OllamaError):
            await self.service.generate_period(
                "hourly", ACTIVATION, ACTIVATION + timedelta(hours=1),
                self.camera_id, ACTIVATION + timedelta(hours=1),
            )
        self.assertEqual(repository.persist.await_args.args[0].status, "TIMEOUT")

    async def _seed_structured_history(self):
        at = ACTIVATION + timedelta(minutes=10)
        entered = _event(self.camera_id, self.session_id, EventType.PERSON_ENTERED, at)
        await self.repositories.persist(entered)
        await self.repositories.persist(
            _event(self.camera_id, self.session_id, EventType.PERSON_PRESENT, at)
        )
        await self.repositories.persist_snapshots(
            (
                OccupancySnapshot(
                    uuid4(),
                    self.camera_id,
                    self.session_id,
                    self.zone_id,
                    at,
                    at + timedelta(seconds=1),
                    2,
                    1,
                    0,
                ),
            )
        )
        await self.repositories.persist_alert(
            AlertRecord(
                alert_id=uuid4(),
                event_time=at,
                created_at=at,
                resolved_at=None,
                rule_id=None,
                event_id=entered.event_id,
                event_event_time=at,
                status="open",
            )
        )
        await self.repositories.upsert_tracks(
            (TrackRecord(TrackIdentity(self.camera_id, self.session_id, 9), at, at),)
        )
        return at

    async def test_hourly_summary_uses_structured_events_occupancy_alerts_and_tracks(self):
        start = ACTIVATION
        end = ACTIVATION + timedelta(hours=1)
        await self._seed_structured_history()

        record = await self.service.generate_period("hourly", start, end, self.camera_id, end)

        self.assertEqual(record.period_type, "hourly")
        self.assertEqual(record.facts["event_counts"][EventType.PERSON_ENTERED.value], 1)
        self.assertEqual(record.facts["tracked_counts"]["track_records"], 1)
        self.assertEqual(record.facts["occupancy"][0]["occupancy_count"], 2)
        self.assertEqual(len(record.facts["alerts"]), 1)
        self.assertEqual(len(record.source_references), 5)
        self.assertEqual(len(self.broadcaster.events), 1)
        self.assertEqual(self.broadcaster.events[0]["event_type"], EventType.SUMMARY_GENERATED.value)

    async def test_weapon_event_is_included_in_summary_and_historical_chat(self):
        at = ACTIVATION + timedelta(minutes=10)
        event = _event(self.camera_id, self.session_id, EventType.WEAPON_DETECTED, at)
        event.weapon_class = "gun"
        event.model_name = "test-detector"
        event.model_version = "test-version"
        event.metadata["verification"] = "unverified"
        await self.repositories.persist(event)
        summary = await self.service.generate_period(
            "hourly", ACTIVATION, ACTIVATION + timedelta(hours=1),
            self.camera_id, ACTIVATION + timedelta(hours=1),
        )
        self.assertEqual(summary.facts["event_counts"]["WEAPON_DETECTED"], 1)
        weapon_fact = next(item for item in summary.facts["events"] if item["event_id"] == str(event.event_id))
        self.assertEqual(weapon_fact["weapon_class"], "gun")
        self.assertEqual(weapon_fact["model_name"], "test-detector")
        self.assertEqual(weapon_fact["verification"], "unverified")

        generator = AsyncMock()
        generator.generate.return_value = "One possible weapon was recorded."
        chat = HistoricalChatService(
            self.repositories, self.repositories, self.repositories, generator,
            ACTIVATION, self.repositories,
        )
        result = await chat.query("Was a weapon detected?", self.camera_id, ACTIVATION + timedelta(hours=1))
        self.assertEqual(result["sources"], ["summaries"])
        self.assertIn("WEAPON_DETECTED: 1", result["answer"])
        generator.generate.assert_not_awaited()

    async def test_daily_weekly_generation_and_idempotent_summary_events(self):
        now = datetime(2026, 12, 7, 2, tzinfo=UTC)
        await self._seed_structured_history()
        scheduler = SummaryScheduler(
            self.service,
            ACTIVATION,
            check_interval_minutes=15,
            enabled_periods=("hourly", "daily", "weekly"),
            scene_interval_minutes=0,
        )

        generated = await scheduler.run_once(now)

        self.assertEqual({item.period_type for item in generated}, {"hourly", "daily", "weekly"})
        self.assertEqual(
            [(item.start_time, item.end_time) for item in generated if item.period_type == "weekly"],
            [(datetime(2026, 11, 30, tzinfo=UTC), datetime(2026, 12, 7, tzinfo=UTC))],
        )
        event_count = len(self.broadcaster.events)
        replayed = await scheduler.run_once(now)
        self.assertEqual(len(replayed), 3)
        self.assertEqual(len(self.broadcaster.events), event_count)

    async def test_scene_summary_is_configurable_and_emits_scene_summarized_event_once(self):
        scheduler = SummaryScheduler(
            self.service,
            ACTIVATION,
            check_interval_minutes=15,
            enabled_periods=(),
            scene_interval_minutes=60,
            camera_id=self.camera_id,
        )
        now = ACTIVATION + timedelta(hours=1, minutes=5)

        await scheduler.run_once(now)
        await scheduler.run_once(now)

        scene_events = [
            item for item in self.broadcaster.events
            if item["event_type"] == EventType.SCENE_SUMMARIZED.value
        ]
        self.assertEqual(len(scene_events), 1)
        self.assertEqual(scene_events[0]["camera_id"], str(self.camera_id))
        self.assertIsNone(scene_events[0]["session_id"])

    async def test_summary_generation_rejects_pre_activation_windows(self):
        with self.assertRaisesRegex(SummaryGenerationError, "activation time"):
            await self.service.generate_period(
                "hourly",
                ACTIVATION - timedelta(hours=1),
                ACTIVATION,
                generated_at=ACTIVATION,
            )
        self.assertEqual(self.generator.facts, [])


class HistoricalSummaryChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_historical_chat_uses_summaries_before_events(self):
        start = datetime(2026, 11, 29, tzinfo=UTC)
        record = SummaryRecord(
            summary_id=uuid4(),
            camera_id=None,
            period_type="daily",
            start_time=start,
            end_time=start + timedelta(days=1),
            summary_text="One person entered the monitored area.",
            generated_at=start + timedelta(days=1),
            facts={"event_counts": {EventType.PERSON_ENTERED.value: 1}},
            source_references=({"type": "events", "id": str(uuid4()), "event_time": start.isoformat()},),
        )
        summaries = AsyncMock()
        summaries.query_summaries.return_value = [record]
        events = AsyncMock()
        occupancy = AsyncMock()
        alerts = AsyncMock()
        generator = AsyncMock()
        generator.generate.return_value = "The stored summary reports one entry."
        service = HistoricalChatService(
            events,
            occupancy,
            alerts,
            generator,
            ACTIVATION,
            summaries,
        )

        result = await service.query(
            "What happened yesterday?",
            now=datetime(2026, 11, 30, 12, tzinfo=UTC),
        )

        self.assertEqual(result["sources"], ["summaries"])
        self.assertEqual(result["source_references"][0]["id"], str(record.summary_id))
        generator.generate.assert_not_awaited()
        self.assertTrue(result["coverage"]["summary_coverage"]["complete"])
        events.query.assert_not_awaited()
        occupancy.query_snapshots.assert_not_awaited()
        alerts.query_alerts.assert_not_awaited()

    async def test_historical_chat_falls_back_to_events_only_when_no_summary_exists(self):
        summaries = AsyncMock()
        summaries.query_summaries.return_value = []
        events = AsyncMock()
        event = _event(
            uuid4(),
            uuid4(),
            EventType.PERSON_ENTERED,
            datetime(2026, 11, 29, 1, tzinfo=UTC),
        )
        events.query.return_value = [event]
        events.count_by_type.return_value = {}
        occupancy = AsyncMock()
        alerts = AsyncMock()
        generator = AsyncMock()
        generator.generate.return_value = "One entry was recorded."
        service = HistoricalChatService(
            events,
            occupancy,
            alerts,
            generator,
            ACTIVATION,
            summaries,
        )

        result = await service.query(
            "Show events yesterday",
            now=datetime(2026, 11, 30, 12, tzinfo=UTC),
        )

        self.assertEqual(result["sources"], ["events"])
        events.query.assert_awaited_once()
        self.assertIn("PERSON_ENTERED", result["answer"])
        generator.generate.assert_not_awaited()


class OllamaSummaryGeneratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_deterministic_summary_preserves_status_and_discloses_unknown_coverage(self):
        generator = DeterministicSummaryTextGenerator()
        facts = {
            "period_start": "2026-11-28T00:00:00Z", "period_end": "2026-11-28T01:00:00Z",
            "camera_id": "camera-1",
            "event_counts": {"FACE_MATCHED": 1, "UNKNOWN_FACE": 1, "WEAPON_DETECTED": 1,
                             "THREAT_DETECTED": 1},
            "events": [
                {"event_type": "WEAPON_DETECTED", "verification": "unverified", "session_id": "session-1"},
                {"event_type": "THREAT_DETECTED", "verification": "confirmed", "session_id": "session-1"},
            ],
            "alerts": [{"severity": "high"}], "tracks": [], "occupancy": [],
        }
        text = await generator.generate(facts)
        for expected in ("FACE_MATCHED: 1", "UNKNOWN_FACE: 1", "1 unverified candidates",
                         "1 temporally confirmed", "Stored alerts in retrieved records: 1",
                         "not a probability", "temporal coverage are not established",
                         "External notification delivery evidence is unavailable"):
            self.assertIn(expected, text)

    async def test_text_workflow_does_not_require_vision_capability(self):
        client = Mock()
        client.chat = AsyncMock(return_value="A concise summary.")
        generator = OllamaSummaryTextGenerator(client)

        result = await generator.generate({"event_counts": {"PERSON_ENTERED": 1}})

        self.assertEqual(result, "A concise summary.")
        request = client.chat.await_args.args[0]
        self.assertEqual(len(request), 2)
        self.assertNotIn("images", request[1])

    async def test_summary_prompt_omits_large_raw_history_but_retains_recorded_facts(self):
        client = Mock()
        client.chat = AsyncMock(return_value="Recorded events.")
        generator = OllamaSummaryTextGenerator(client)
        facts = {
            "event_counts": {"FACE_MATCHED": 1, "THREAT_DETECTED": 1},
            "tracked_counts": {"track_records": 50},
            "events": [{"event_type": "THREAT_DETECTED", "event_time": "2026-11-28T00:00:00Z",
                        "confidence": 0.9, "verification": "confirmed", "description": "x" * 10000},
                       {"event_type": "WEAPON_DETECTED", "event_time": "2026-11-28T00:00:01Z",
                        "confidence": 0.8, "verification": "private" * 10000}],
            "alerts": [{"severity": "high"}],
            "tracks": [{"description": "x" * 10000}] * 100,
            "occupancy": [{"description": "x" * 10000}] * 100,
        }
        await generator.generate(facts)
        messages = client.chat.await_args.args[0]
        payload = json.loads(messages[1]["content"].split("\n", 1)[1])
        self.assertEqual(payload["event_counts"], facts["event_counts"])
        self.assertEqual(payload["recorded_alerts"], 1)
        self.assertEqual(payload["sampled_event_highlights"][0]["verification"], "confirmed")
        self.assertIsNone(payload["sampled_event_highlights"][1]["verification"])
        self.assertNotIn("description", payload["sampled_event_highlights"][0])
        self.assertLess(len(messages[1]["content"]), 3000)
        self.assertIn("coverage is unknown", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
