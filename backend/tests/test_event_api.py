import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import jwt
from fastapi import FastAPI

from api.events import create_events_router
from app.config import Settings
from app.events import EventEnvelope, EventType
from core.auth import JWTAuthenticator
from repositories.postgres_events import EventRepositoryError


SECRET = "test-only-signing-key-with-at-least-32-bytes"
ISSUER = "https://issuer.example.test"
AUDIENCE = "cammate-v2"


def token(role="viewer"):
    return jwt.encode(
        {
            "sub": "reader",
            "role": role,
            "iss": ISSUER,
            "aud": AUDIENCE,
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        },
        SECRET,
        algorithm="HS256",
    )


class EventApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        settings = Settings(
            _env_file=None,
            v2_auth_enabled=True,
            v2_jwt_secret=SECRET,
            v2_jwt_issuer=ISSUER,
            v2_jwt_audience=AUDIENCE,
        )
        self.auth = JWTAuthenticator(settings)
        self.event = EventEnvelope(
            event_id=uuid4(),
            event_type=EventType.PERSON_ENTERED,
            camera_id=uuid4(),
            session_id=uuid4(),
            event_time=datetime.now(timezone.utc),
            track_id=21,
            zone="front-door",
        )
        self.repository = AsyncMock()
        self.repository.query.return_value = [self.event]
        self.repository.get.return_value = self.event
        self.app = FastAPI()
        self.app.include_router(
            create_events_router(self.repository, self.auth),
            prefix="/api/v1",
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_event_list_and_timeline_are_protected_and_paginated(self):
        headers = {"Authorization": f"Bearer {token()}"}
        response = await self.client.get(
            "/api/v1/events",
            params={"page": 2, "size": 20, "camera_id": str(self.event.camera_id)},
            headers=headers,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["page"], 2)
        self.assertEqual(response.json()["size"], 20)
        expected_timestamp = self.event.event_time.isoformat().replace("+00:00", "Z")
        self.assertEqual(response.json()["items"][0]["timestamp"], expected_timestamp)
        self.assertEqual(self.repository.query.await_args.args[0].offset, 20)

        timeline = await self.client.get("/api/v1/events/timeline", headers=headers)
        self.assertEqual(timeline.status_code, 200)
        unauthorized = await self.client.get("/api/v1/events")
        self.assertEqual(unauthorized.status_code, 401)

    async def test_event_lookup_and_validation(self):
        headers = {"Authorization": f"Bearer {token()}"}
        found = await self.client.get(f"/api/v1/events/{self.event.event_id}", headers=headers)
        self.assertEqual(found.status_code, 200)
        self.assertEqual(found.json()["event_id"], str(self.event.event_id))

        invalid_time = await self.client.get(
            f"/api/v1/events/{self.event.event_id}",
            params={"event_time": "2026-11-28T10:00:00"},
            headers=headers,
        )
        self.assertEqual(invalid_time.status_code, 422)

        invalid_pagination = await self.client.get(
            "/api/v1/events?page=0",
            headers=headers,
        )
        self.assertEqual(invalid_pagination.status_code, 422)

    async def test_store_errors_are_not_returned_as_empty_success(self):
        self.repository.query.side_effect = EventRepositoryError("database down")
        response = await self.client.get(
            "/api/v1/events",
            headers={"Authorization": f"Bearer {token('operator')}"},
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Event store is unavailable")

    async def test_weapon_event_filter_and_payload(self):
        weapon = self.event.model_copy(update={"event_type": EventType.WEAPON_DETECTED})
        weapon.weapon_class = "gun"
        self.repository.query.return_value = [weapon]
        response = await self.client.get(
            "/api/v1/events",
            params={"event_type": "WEAPON_DETECTED"},
            headers={"Authorization": f"Bearer {token('operator')}"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.repository.query.await_args.args[0].event_type, EventType.WEAPON_DETECTED)
        self.assertEqual(response.json()["items"][0]["event_type"], "WEAPON_DETECTED")
        self.assertNotIn("weapon_class", response.json()["items"][0])


if __name__ == "__main__":
    unittest.main()
