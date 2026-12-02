import unittest
from datetime import datetime, timezone
from uuid import UUID

from pydantic import ValidationError

from app.events import EventEnvelope, EventType


class EventEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.event_id = UUID("c97b350d-43e8-47f3-908e-d5a348067c52")
        self.payload = {
            "event_id": str(self.event_id),
            "event_type": "SCENE_SUMMARIZED",
            "camera_id": "0cb04685-5415-44fd-98bc-0e450fed256a",
            "session_id": "b7ee85fa-4ffc-4d66-96ca-4b19e323bf7d",
            "timestamp": "2025-02-01T10:00:00+02:00",
            "summary": "A person is entering the room.",
        }

    def test_api_timestamp_maps_to_utc_event_time_and_preserves_scene_fields(self):
        event = EventEnvelope.model_validate(self.payload)

        self.assertEqual(event.event_type, EventType.SCENE_SUMMARIZED)
        self.assertEqual(event.event_time, datetime(2025, 2, 1, 8, tzinfo=timezone.utc))
        self.assertEqual(event.summary, "A person is entering the room.")
        api_event = event.to_api()
        self.assertEqual(api_event["timestamp"], "2025-02-01T08:00:00Z")
        self.assertNotIn("created_at", api_event)
        self.assertEqual(api_event["summary"], "A person is entering the room.")

    def test_created_at_defaults_to_aware_utc(self):
        event = EventEnvelope.model_validate(self.payload)

        self.assertIsNotNone(event.created_at.tzinfo)
        self.assertEqual(event.created_at.utcoffset().total_seconds(), 0)

    def test_rejects_naive_timestamps_and_invalid_confidence(self):
        with self.subTest("naive timestamp"):
            with self.assertRaises(ValidationError):
                EventEnvelope.model_validate({**self.payload, "timestamp": "2025-02-01T10:00:00"})
        with self.subTest("invalid confidence"):
            with self.assertRaises(ValidationError):
                EventEnvelope.model_validate({**self.payload, "confidence": 1.1})

    def test_only_legacy_and_summary_events_may_omit_camera_or_session(self):
        legacy = {
            **self.payload,
            "event_type": EventType.PERSON_PRESENT.value,
            "camera_id": None,
            "session_id": None,
            "metadata": {"legacy": {"source_id": 5}},
        }
        self.assertIsNone(EventEnvelope.model_validate(legacy).camera_id)

        with self.assertRaises(ValidationError):
            EventEnvelope.model_validate({**legacy, "metadata": {}})
        with self.assertRaises(ValidationError):
            EventEnvelope.model_validate({**self.payload, "event_type": EventType.PERSON_PRESENT.value, "session_id": None})

        summary = EventEnvelope.model_validate(
            {
                **self.payload,
                "camera_id": None,
                "session_id": None,
                "metadata": {},
            }
        )
        self.assertEqual(summary.event_type, EventType.SCENE_SUMMARIZED)


if __name__ == "__main__":
    unittest.main()
