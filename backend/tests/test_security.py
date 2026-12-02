import asyncio
import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock, patch
from pathlib import Path
from uuid import uuid4

import httpx
import jwt
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient
from fastapi.staticfiles import StaticFiles

from api.events import create_events_router
from api.historical_chat import create_historical_chat_router
from api.history import create_history_router
from api.login import create_login_router
from app.config import Settings
from tests.pg_support import PostgresFixture, requires_postgres
from app.monitor import Hub
from app.events import EventEnvelope, EventType
from core.auth import JWTAuthenticator, Principal, UserRole, hash_login_password, verify_login_password
from services.history.chat import HistoricalChatService
from services.history.models import AlertRecord, SummaryRecord

UTC = timezone.utc
SECRET = "test-only-signing-key-with-at-least-32-bytes"
ISSUER = "https://issuer.example.test"
AUDIENCE = "cammate-v2"


def authenticator():
    return JWTAuthenticator(Settings(
        _env_file=None, v2_auth_enabled=True, v2_jwt_secret=SECRET,
        v2_jwt_issuer=ISSUER, v2_jwt_audience=AUDIENCE,
    ))


def token(role="viewer", *, seconds=300, secret=SECRET):
    return jwt.encode({
        "sub": "security-test", "role": role, "iss": ISSUER, "aud": AUDIENCE,
        "exp": datetime.now(UTC) + timedelta(seconds=seconds),
    }, secret, algorithm="HS256")


def headers(role):
    return {"Authorization": f"Bearer {token(role)}"}


def event(kind, face_id):
    return EventEnvelope(
        event_id=uuid4(), event_type=kind, camera_id=uuid4(), session_id=uuid4(),
        event_time=datetime.now(UTC), face_id=str(face_id),
        metadata={"nested": {"face_id": str(face_id)}},
        description=f"sensitive face identifier {face_id}",
    )


class LocalLoginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.password = "test-only-strong-password"
        cls.password_hash = hash_login_password(cls.password)

    def client(self, password_hash=None):
        settings = Settings(
            _env_file=None, v2_auth_enabled=True, v2_jwt_secret=SECRET,
            v2_jwt_issuer=ISSUER, v2_jwt_audience=AUDIENCE,
            cammate_login_username="admin", cammate_login_password_hash=password_hash,
        )
        app = FastAPI()
        app.include_router(create_login_router(settings), prefix="/api")
        return TestClient(app), JWTAuthenticator(settings)

    def test_valid_login_issues_admin_jwt_and_wrong_credentials_fail(self):
        client, auth = self.client(self.password_hash)
        with client:
            for username, password in [("admin", "wrong-password"), ("wrong", self.password)]:
                response = client.post("/api/login", json={"username": username, "password": password})
                self.assertEqual(response.status_code, 401)
                self.assertEqual(response.json()["detail"], "Invalid username or password")
            response = client.post("/api/login", json={"username": "admin", "password": self.password})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["cache-control"], "no-store")
            principal = auth.authenticate(response.json()["access_token"])
            self.assertEqual((principal.subject, principal.role), ("admin", UserRole.ADMIN))
            self.assertEqual(response.json()["expires_in"], 3600)

    def test_unconfigured_and_invalid_hash_fail_closed(self):
        for value in (None, "invalid"):
            client, _ = self.client(value)
            with client:
                self.assertEqual(client.post(
                    "/api/login", json={"username": "admin", "password": self.password},
                ).status_code, 503)

    def test_login_attempts_are_bounded(self):
        client, _ = self.client(self.password_hash)
        with client:
            for _ in range(5):
                self.assertEqual(client.post(
                    "/api/login", json={"username": "admin", "password": "wrong"},
                ).status_code, 401)
            self.assertEqual(client.post(
                "/api/login", json={"username": "admin", "password": self.password},
            ).status_code, 429)

    def test_password_hash_is_salted_and_verifies(self):
        self.assertNotEqual(hash_login_password(self.password), self.password_hash)
        self.assertTrue(verify_login_password(self.password, self.password_hash))
        self.assertFalse(verify_login_password("wrong", self.password_hash))
        minimum = "12345678"
        self.assertTrue(verify_login_password(minimum, hash_login_password(minimum)))
        with self.assertRaises(ValueError):
            hash_login_password("1234567")


class WebSocketAuthenticationTests(unittest.TestCase):
    def setUp(self):
        from app import main
        self.main = main
        self.hub = Hub()
        self.auth_patch = patch.object(main, "authenticator", authenticator())
        self.hub_patch = patch.object(main, "hub", self.hub)
        self.auth_patch.start()
        self.hub_patch.start()
        self.addCleanup(self.auth_patch.stop)
        self.addCleanup(self.hub_patch.stop)
        app = FastAPI()
        app.websocket("/api/ws")(main.ws_endpoint)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_anonymous_invalid_expired_and_unknown_role_are_rejected(self):
        cases = [
            {},
            {"headers": {"Authorization": "Bearer invalid"}},
            {"headers": {"Authorization": f"Bearer {token(seconds=-10)}"}},
            {"headers": {"Authorization": f"Bearer {token('unrecognized')}"}},
            {"headers": {"Authorization": f"Bearer {token(secret='wrong-key-that-is-at-least-32-bytes-long')}"}},
            {"headers": {"Authorization": f"Bearer {jwt.encode({'sub': 'test', 'role': 'admin', 'iss': ISSUER, 'aud': AUDIENCE}, SECRET, algorithm='HS256')}"}},
            {"headers": {"Authorization": f"Bearer {jwt.encode({'sub': 'test', 'role': 'admin', 'iss': 'wrong', 'aud': AUDIENCE, 'exp': datetime.now(UTC) + timedelta(minutes=5)}, SECRET, algorithm='HS256')}"}},
            {"headers": {"Authorization": f"Bearer {jwt.encode({'sub': 'test', 'role': 'admin', 'iss': ISSUER, 'aud': 'wrong', 'exp': datetime.now(UTC) + timedelta(minutes=5)}, SECRET, algorithm='HS256')}"}},
            {"subprotocols": ["cammate.jwt", token(seconds=-10)]},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=list(kwargs)), self.assertRaises(WebSocketDisconnect) as error:
                with self.client.websocket_connect("/api/ws", **kwargs):
                    self.fail("unauthorized WebSocket was accepted")
            self.assertEqual(error.exception.code, 1008)
        self.assertEqual(len(self.hub.clients), 0)

    def test_auth_disabled_fails_closed(self):
        with patch.object(self.main, "authenticator", None):
            with self.assertRaises(WebSocketDisconnect):
                with self.client.websocket_connect("/api/ws", headers=headers("admin")):
                    self.fail("WebSocket was accepted without authentication configuration")

    def test_all_roles_authenticate_and_browser_token_is_not_echoed(self):
        for role in ("viewer", "operator", "admin"):
            with self.subTest(role=role):
                credential = token(role)
                with self.client.websocket_connect(
                    "/api/ws", subprotocols=["cammate.jwt", credential],
                ) as websocket:
                    self.assertEqual(websocket.accepted_subprotocol, "cammate.jwt")
                    self.assertEqual(len(self.hub.clients), 1)
                    websocket.send_text("ping")
                self.assertEqual(len(self.hub.clients), 0)
        with self.client.websocket_connect("/api/ws", headers=headers("operator")):
            self.assertEqual(len(self.hub.clients), 1)

    def test_active_socket_closes_after_token_expiry(self):
        with self.client.websocket_connect(
            "/api/ws", headers={"Authorization": f"Bearer {token(seconds=2)}"},
        ) as websocket:
            time.sleep(2.1)
            with self.assertRaises(WebSocketDisconnect) as error:
                websocket.receive_text()
            self.assertEqual(error.exception.code, 1008)


class WebSocketFanoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_operator_rejects_non_allowlisted_weapon_verification(self):
        hub = Hub()
        client = Mock(accept=AsyncMock(), send_text=AsyncMock())
        await hub.add(client, authenticator(), token("operator"))
        threat = event(EventType.THREAT_DETECTED, uuid4()).model_copy(update={
            "metadata": {"verification": "private identifier", "evidence": "private"},
        })
        await hub.broadcast(threat.to_api())
        message = json.loads(client.send_text.await_args.args[0])
        self.assertNotIn("metadata", message)
        self.assertNotIn("private", json.dumps(message))

    async def test_threat_snapshot_and_face_fields_are_hidden_from_operator(self):
        hub = Hub()
        auth = authenticator()
        viewer, operator, admin = (Mock(accept=AsyncMock(), send_text=AsyncMock()) for _ in range(3))
        for role, client in (("viewer", viewer), ("operator", operator), ("admin", admin)):
            await hub.add(client, auth, token(role))
        face_id = uuid4()
        threat = event(EventType.THREAT_DETECTED, face_id).model_copy(update={
            "snapshot_path": "/api/snapshots/weapon/private.jpg",
            "metadata": {"verification": "confirmed", "face_id": str(face_id), "evidence": "private"},
        })
        await hub.broadcast(threat.to_api())
        viewer.send_text.assert_not_awaited()
        operator_message = json.loads(operator.send_text.await_args.args[0])
        self.assertEqual(operator_message["event_type"], "THREAT_DETECTED")
        self.assertEqual(operator_message["metadata"], {"verification": "confirmed"})
        self.assertNotIn("snapshot_path", operator_message)
        self.assertNotIn(str(face_id), json.dumps(operator_message))
        self.assertNotIn("private", json.dumps(operator_message))
        self.assertIn("snapshot_path", json.loads(admin.send_text.await_args.args[0]))

    async def test_roles_filter_events_nested_face_data_and_legacy_alerts(self):
        hub = Hub()
        auth = authenticator()
        clients = {}
        for role in ("viewer", "operator", "admin"):
            clients[role] = Mock(accept=AsyncMock(), send_text=AsyncMock())
            await hub.add(clients[role], auth, token(role))

        face_id = uuid4()
        face = event(EventType.FACE_MATCHED, face_id)
        unknown = event(EventType.UNKNOWN_FACE, face_id)
        entered = event(EventType.PERSON_ENTERED, face_id)
        present = event(EventType.PERSON_PRESENT, face_id)
        for item in (face, unknown, entered, present):
            await hub.broadcast(item.to_api())
        await hub.broadcast({"type": "event", "event": {"kind": "face_match", "face_id": str(face_id)}})

        messages = {
            role: [json.loads(call.args[0]) for call in ws.send_text.await_args_list]
            for role, ws in clients.items()
        }
        self.assertEqual([msg.get("event_type") for msg in messages["viewer"]], ["PERSON_ENTERED", None])
        self.assertEqual([msg.get("event_type") for msg in messages["operator"]],
                         ["PERSON_ENTERED", "PERSON_PRESENT", None])
        self.assertEqual(len(messages["admin"]), 5)
        for role in ("viewer", "operator"):
            self.assertNotIn(str(face_id), json.dumps(messages[role]))
            self.assertEqual(messages[role][-1], {"type": "generic_alert"})
        self.assertIn(str(face_id), json.dumps(messages["admin"]))

    async def test_expired_client_is_removed_before_fanout(self):
        hub = Hub()
        auth = authenticator()
        ws = Mock(accept=AsyncMock(), send_text=AsyncMock())
        credential = token("admin", seconds=2)
        await hub.add(ws, auth, credential)
        await asyncio.sleep(2.1)
        await hub.broadcast(event(EventType.FACE_MATCHED, uuid4()).to_api())
        ws.send_text.assert_not_awaited()
        self.assertNotIn(ws, hub.clients)


@requires_postgres
class AccessApiTests(PostgresFixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.face_id = uuid4()
        self.entered = event(EventType.PERSON_ENTERED, self.face_id)
        self.present = event(EventType.PERSON_PRESENT, self.face_id)
        self.face = event(EventType.FACE_MATCHED, self.face_id)
        self.unknown = event(EventType.UNKNOWN_FACE, self.face_id)
        self.events = AsyncMock()
        self.events.query.return_value = [self.entered, self.present, self.face, self.unknown]
        self.events.get.return_value = self.face
        self.occupancy = AsyncMock()
        self.occupancy.current_snapshots.return_value = []
        self.tracks = AsyncMock()
        self.alerts = AsyncMock()
        stamp = datetime.now(UTC)
        self.alerts.query_alerts.return_value = [AlertRecord(
            alert_id=uuid4(), event_time=stamp, created_at=stamp, resolved_at=None,
            rule_id=None, event_id=self.face.event_id, event_event_time=stamp,
            status="open", metadata={"face_id": str(self.face_id)},
        )]
        self.summary = SummaryRecord(
            summary_id=uuid4(), camera_id=self.face.camera_id, period_type="hourly",
            start_time=stamp - timedelta(minutes=5), end_time=stamp,
            generated_at=stamp, summary_text=f"FACE_MATCHED {self.face_id}",
            facts={"event_counts": {"FACE_MATCHED": 1, "UNKNOWN_FACE": 1, "PERSON_ENTERED": 1}},
            source_references=({"type": "face_history", "id": str(self.face.event_id)},),
        )
        self.summaries = AsyncMock()
        self.summaries.query_summaries.return_value = [self.summary]
        self.faces = AsyncMock()
        service = HistoricalChatService(
            self.events, self.occupancy, self.alerts, AsyncMock(),
            stamp - timedelta(days=1), self.summaries, self.faces,
        )
        app = FastAPI()
        auth = authenticator()
        app.include_router(create_events_router(self.events, auth), prefix="/api/v1")
        app.include_router(create_history_router(
            self.tracks, self.occupancy, self.alerts, auth, self.summaries,
        ), prefix="/api/v1")
        app.include_router(create_historical_chat_router(service, auth), prefix="/api/v1")
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def test_event_lists_lookup_and_filters_enforce_roles(self):
        self.assertEqual((await self.client.get("/api/v1/events")).status_code, 401)
        for role, allowed in (("viewer", ["PERSON_ENTERED"]),
                              ("operator", ["PERSON_ENTERED", "PERSON_PRESENT"]),
                              ("admin", ["PERSON_ENTERED", "PERSON_PRESENT", "FACE_MATCHED", "UNKNOWN_FACE"])):
            with self.subTest(role=role):
                response = await self.client.get("/api/v1/events", headers=headers(role))
                self.assertEqual(response.status_code, 200)
                self.assertEqual([item["event_type"] for item in response.json()["items"]], allowed)
                if role != "admin":
                    self.assertNotIn(str(self.face_id), response.text)
                    lookup = await self.client.get(f"/api/v1/events/{self.face.event_id}", headers=headers(role))
                    self.assertEqual(lookup.status_code, 404)
                    filtered = await self.client.get(
                        "/api/v1/events", params={"event_type": "UNKNOWN_FACE"}, headers=headers(role),
                    )
                    self.assertEqual(filtered.status_code, 403)
        self.assertIn(str(self.face_id), response.text)

    async def test_history_roles_summaries_and_generic_alerts(self):
        for role in ("viewer", "operator"):
            alert = await self.client.get("/api/v1/alerts", headers=headers(role))
            self.assertEqual(alert.status_code, 200)
            self.assertNotIn(str(self.face_id), alert.text)
            self.assertNotIn(str(self.face.event_id), alert.text)
            if role == "viewer":
                self.assertNotIn("alert_id", alert.json()["items"][0])
            else:
                self.assertIn("alert_id", alert.json()["items"][0])
            summary = await self.client.get("/api/v1/summaries/hourly", headers=headers(role))
            self.assertEqual(summary.status_code, 403)
        admin_alert = await self.client.get("/api/v1/alerts", headers=headers("admin"))
        self.assertIn(str(self.face_id), admin_alert.text)
        params = {"start_time": self.summary.start_time.isoformat(), "end_time": self.summary.end_time.isoformat()}
        admin_summary = await self.client.get("/api/v1/summaries/hourly", params=params, headers=headers("admin"))
        self.assertEqual(admin_summary.status_code, 200)
        self.assertIn(str(self.face_id), admin_summary.text)
        self.assertEqual((await self.client.get("/api/v1/occupancy/current", headers=headers("viewer"))).status_code, 200)
        self.assertEqual((await self.client.get("/api/v1/occupancy", headers=headers("viewer"))).status_code, 403)
        self.assertEqual((await self.client.get("/api/v1/tracks", headers=headers("viewer"))).status_code, 403)

    async def test_chat_summary_and_event_fallback_do_not_leak_face_records(self):
        for role in ("viewer", "operator"):
            summary = await self.client.post(
                "/api/v1/chat/query", json={"question": "Summarize activity"}, headers=headers(role),
            )
            self.assertEqual(summary.status_code, 200)
            self.assertNotIn("FACE_MATCHED", summary.text)
            self.assertNotIn("UNKNOWN_FACE", summary.text)
            self.assertNotIn(str(self.face_id), summary.text)
            denied = await self.client.post(
                "/api/v1/chat/query", json={"question": "Was a face recognized?"}, headers=headers(role),
            )
            self.assertEqual(denied.status_code, 403)
        self.summaries.query_summaries.return_value = []
        for role in ("viewer", "operator"):
            fallback = await self.client.post(
                "/api/v1/chat/query", json={"question": "What happened?"}, headers=headers(role),
            )
            self.assertEqual(fallback.status_code, 200)
            self.assertNotIn(str(self.face.event_id), fallback.text)
            self.assertNotIn("FACE_MATCHED", fallback.text)
        admin = await self.client.post(
            "/api/v1/chat/query", json={"question": "Was a face recognized?"}, headers=headers("admin"),
        )
        self.assertEqual(admin.status_code, 200)
        self.assertIn("FACE_MATCHED", admin.text)

    async def test_chat_generic_alert_does_not_expose_linked_event_or_alert_reference(self):
        self.summaries.query_summaries.return_value = []
        alert = self.alerts.query_alerts.return_value[0]
        for role in ("viewer", "operator"):
            result = await self.client.post(
                "/api/v1/chat/query", json={"question": "Were any alerts generated?"}, headers=headers(role),
            )
            self.assertEqual(result.status_code, 200)
            self.assertIn("recorded an alert", result.json()["answer"].casefold())
            self.assertNotIn(str(alert.alert_id), result.text)
            self.assertNotIn(str(self.face.event_id), result.text)

    async def test_chat_summary_alert_does_not_expose_face_or_alert_reference(self):
        alert = self.alerts.query_alerts.return_value[0]
        self.summary.facts["alerts"] = [{
            "alert_id": str(alert.alert_id), "event_id": str(self.face.event_id),
            "event_time": alert.event_time.isoformat(), "status": "open",
        }]
        for role in ("viewer", "operator"):
            result = await self.client.post(
                "/api/v1/chat/query", json={"question": "Were any alerts generated?"}, headers=headers(role),
            )
            self.assertEqual(result.status_code, 200)
            self.assertIn("an alert", result.json()["answer"])
            self.assertNotIn(str(alert.alert_id), result.text)
            self.assertNotIn(str(self.face.event_id), result.text)

    async def test_legacy_event_and_administrative_routes_are_gated(self):
        from app import main
        legacy_event = {
            "id": 7, "created_at": 1.0, "rule_name": str(self.face_id),
            "message": f"face {self.face_id}", "kind": "face_match",
            "actions": [], "results": {},
        }
        with patch.object(main, "authenticator", authenticator()), \
                patch.object(main.db, "list_events", return_value=[legacy_event]):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app), base_url="http://test",
            ) as client:
                self.assertEqual((await client.get("/api/events")).status_code, 401)
                for role in ("viewer", "operator"):
                    response = await client.get("/api/events", headers=headers(role))
                    self.assertEqual(response.status_code, 200)
                    self.assertNotIn(str(self.face_id), response.text)
                    self.assertNotIn("id", response.json()[0])
                    self.assertEqual((await client.delete("/api/events", headers=headers(role))).status_code, 403)
                    self.assertEqual((await client.post("/api/source", headers=headers(role), json={})).status_code, 403)
                    self.assertEqual((await client.get("/api/rules", headers=headers(role))).status_code, 403)
                    self.assertEqual((await client.post(
                        "/api/chat", headers=headers(role), json={"message": "What is happening?"},
                    )).status_code, 403)
                admin = await client.get("/api/events", headers=headers("admin"))
                self.assertIn(str(self.face_id), admin.text)

    async def test_media_and_status_do_not_expose_face_information(self):
        from app import main
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "face.jpg").write_bytes(b"test-image")
            Path(directory, "weapon").mkdir()
            Path(directory, "weapon", "private.jpg").write_bytes(b"test-image")
            face_runner = Mock(status=Mock(return_value={
                "enabled": True, "state": "running", "ready": True,
                "last_event_types": ["FACE_MATCHED"], "face_id": str(self.face_id),
            }))
            with patch.object(main, "authenticator", authenticator()), \
                    patch.object(main, "snapshot_files", StaticFiles(directory=directory)), \
                    patch.object(main, "reference_files", StaticFiles(directory=directory)), \
                    patch.object(main, "face_runner", face_runner), \
                    patch.object(main.monitor, "status", return_value={
                        "people_count": 1, "summary": f"face {self.face_id}",
                    }), \
                    patch.object(main.db, "event_stats", return_value={"total": 0, "last24h": 0}):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=main.app), base_url="http://test",
                ) as client:
                    for path in ("/api/snapshots/face.jpg", "/api/snapshots/weapon/private.jpg", "/api/refs/face.jpg",
                                 "/api/monitor/frame/1", "/api/stream.mjpg"):
                        self.assertEqual((await client.get(path)).status_code, 401)
                        for role in ("viewer", "operator"):
                            self.assertEqual((await client.get(path, headers=headers(role))).status_code, 403)
                    for path in ("/api/snapshots/face.jpg", "/api/snapshots/weapon/private.jpg", "/api/refs/face.jpg"):
                        response = await client.get(path, headers=headers("admin"))
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.content, b"test-image")
                        self.assertEqual(response.headers["cache-control"], "no-store")
                    for role in ("viewer", "operator"):
                        status = await client.get("/api/status", headers=headers(role))
                        self.assertEqual(status.status_code, 200)
                        self.assertNotIn(str(self.face_id), status.text)
                        self.assertNotIn("FACE_MATCHED", status.text)
                    admin = await client.get("/api/status", headers=headers("admin"))
                    self.assertIn(str(self.face_id), admin.text)

    async def test_stream_does_not_send_frame_if_token_expires_during_encoding(self):
        from app import main
        source = Mock()
        source.latest.return_value = (1, np.zeros((2, 2, 3), dtype=np.uint8))
        request = Mock(headers={"authorization": "Bearer test"}, is_disconnected=AsyncMock(return_value=False))
        auth = Mock(authenticate=Mock(side_effect=[
            Principal("admin", UserRole.ADMIN), HTTPException(status_code=401),
        ]))
        with patch.object(main, "authenticator", auth), \
                patch.object(main, "source", source), \
                patch.object(main, "encode_jpeg", return_value=b"frame"):
            response = await main.stream(request, boxes=False)
            with self.assertRaises(StopAsyncIteration):
                await anext(response.body_iterator)
