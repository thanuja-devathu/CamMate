from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4
from unittest.mock import MagicMock, Mock, patch

import httpx
import jwt
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from api.health import create_health_router
from app.config import Settings
from app import preflight
from app.events import EventEnvelope
from core.auth import JWTAuthenticator, UserRole
from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import EventQuery
from services.camera_registry import CameraRegistry, CameraSessionError
from services.events.service import EventService


SECRET = "test-only-signing-key-with-at-least-32-bytes"
ISSUER = "https://issuer.example.test"
AUDIENCE = "cammate-v2"


def settings(**overrides):
    return Settings(_env_file=None, **overrides)


def event():
    return EventEnvelope(
        event_id=uuid4(),
        event_type="SCENE_SUMMARIZED",
        camera_id=uuid4(),
        session_id=uuid4(),
        event_time=datetime.now(timezone.utc),
        summary="Current scene summary",
    )


class V2ConfigurationTests(unittest.TestCase):
    def test_optional_features_are_off_by_default(self):
        config = settings()

        self.assertIsNone(config.postgres_admin_dsn)
        self.assertFalse(config.v2_tracking_enabled)
        self.assertFalse(config.v2_auth_enabled)
        self.assertFalse(config.v2_retention_enabled)
        self.assertEqual(
            (
                config.event_retention_days,
                config.snapshot_retention_days,
                config.face_retention_days,
                config.summary_retention_days,
            ),
            (7, 7, 30, 365),
        )
        self.assertEqual(config.track_retention_days, 30)
        self.assertEqual(config.v2_retention_interval_hours, 24)

    def test_retention_periods_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "greater than or equal to 1"):
            settings(track_retention_days=0)

    def test_summary_generation_is_opt_in_and_requires_a_generation_target(self):
        config = settings()
        self.assertFalse(config.v2_summary_enabled)
        with self.assertRaisesRegex(ValueError, "At least one summary period"):
            settings(
                v2_summary_enabled=True,
                v2_summary_hourly_enabled=False,
                v2_summary_daily_enabled=False,
                v2_summary_weekly_enabled=False,
                v2_scene_summary_interval_minutes=0,
            )

    def test_database_url_must_be_postgres_and_pool_bounds_valid(self):
        with self.assertRaisesRegex(ValueError, "database name"):
            settings(postgres_admin_dsn="https://db.example.test/not-postgres")
        with self.assertRaisesRegex(ValueError, "MIN_POOL_SIZE"):
            settings(v2_postgres_min_pool_size=3, v2_postgres_max_pool_size=2)

    def test_activation_boundary_is_timezone_aware_with_a_default(self):
        self.assertEqual(settings().v2_activation_time, datetime(2000, 1, 1, tzinfo=timezone.utc))
        with self.assertRaisesRegex(ValueError, "timezone"):
            settings(v2_activation_time=datetime(2026, 11, 28))
        configured = settings(v2_activation_time=datetime.fromisoformat("2026-11-28T00:00:00+05:30"))
        self.assertEqual(configured.v2_activation_time, datetime(2026, 11, 27, 18, 30, tzinfo=timezone.utc))

    def test_opt_in_tracking_requires_zone_file_and_yolo(self):
        with self.assertRaisesRegex(ValueError, "CAMMATE_ZONE_CONFIG"):
            settings(
                v2_tracking_enabled=True,
                v2_activation_time=datetime(2026, 11, 28, tzinfo=timezone.utc),
            )
        with self.assertRaisesRegex(ValueError, "YOLO_ENABLED"):
            settings(
                v2_tracking_enabled=True,
                v2_activation_time=datetime(2026, 11, 28, tzinfo=timezone.utc),
                v2_tracking_zone_config=Path("zones.json"),
                yolo_enabled=False,
            )

        configured = settings(
            v2_tracking_enabled=True,
            v2_activation_time=datetime(2026, 11, 28, tzinfo=timezone.utc),
            v2_tracking_zone_config=Path("zones.json"),
        )
        self.assertTrue(configured.v2_tracking_enabled)
        self.assertEqual(configured.v2_tracking_low_confidence, 0.1)

    def test_activation_time_reads_the_documented_environment_variable(self):
        with patch.dict(os.environ, {"CAMMATE_V2_ACTIVATION_TIME": "2026-11-28T00:00:00Z"}):
            configured = Settings(
                _env_file=None,
                postgres_admin_dsn="postgresql://user:secret@localhost/cammate",
            )

        self.assertEqual(configured.v2_activation_time, datetime(2026, 11, 28, tzinfo=timezone.utc))

    def test_auth_requires_secret_issuer_and_audience(self):
        with self.assertRaises(ValueError):
            settings(v2_auth_enabled=True, v2_jwt_secret="short")
        with self.assertRaisesRegex(ValueError, "ISSUER"):
            settings(v2_auth_enabled=True, v2_jwt_secret=SECRET)
        configured = settings(
            v2_auth_enabled=True,
            v2_jwt_secret=SECRET,
            v2_jwt_issuer=ISSUER,
            v2_jwt_audience=AUDIENCE,
        )

        self.assertNotIn(SECRET, repr(configured))


class JWTAuthenticationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.auth = JWTAuthenticator(settings(
            v2_auth_enabled=True,
            v2_jwt_secret=SECRET,
            v2_jwt_issuer=ISSUER,
            v2_jwt_audience=AUDIENCE,
        ))

    def token(self, role="viewer", **changes):
        claims = {
            "sub": "operator-123",
            "role": role,
            "iss": ISSUER,
            "aud": AUDIENCE,
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        }
        claims.update(changes)
        return jwt.encode(claims, SECRET, algorithm="HS256")

    async def test_roles_follow_viewer_operator_admin_hierarchy(self):
        viewer = self.auth.require_role(UserRole.VIEWER)
        operator = self.auth.require_role(UserRole.OPERATOR)
        admin = self.auth.require_role(UserRole.ADMIN)
        viewer_credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=self.token())

        self.assertEqual((await viewer(viewer_credentials)).role, UserRole.VIEWER)
        with self.assertRaises(HTTPException) as denied:
            await operator(viewer_credentials)
        self.assertEqual(denied.exception.status_code, 403)

        admin_credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=self.token("admin"))
        self.assertEqual((await operator(admin_credentials)).role, UserRole.ADMIN)
        self.assertEqual((await admin(admin_credentials)).subject, "operator-123")

    async def test_missing_bad_expired_or_wrong_audience_tokens_fail_closed(self):
        viewer = self.auth.require_role(UserRole.VIEWER)
        with self.assertRaises(HTTPException) as missing:
            await viewer(None)
        self.assertEqual(missing.exception.status_code, 401)

        bad_tokens = (
            "not-a-jwt",
            self.token(exp=datetime.now(timezone.utc) - timedelta(minutes=1)),
            self.token(aud="other-service"),
            self.token(role="root"),
        )
        for token in bad_tokens:
            with self.subTest(token=token[:10]), self.assertRaises(HTTPException):
                self.auth.authenticate(token)


class PostgresPoolTests(unittest.TestCase):
    def pool(self):
        pool = MagicMock()
        connection = MagicMock()
        cursor = MagicMock()
        cursor.fetchone.return_value = (1,)
        pool.connection.return_value.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor
        return pool, cursor

    def test_pool_open_check_and_close_use_bounded_configuration(self):
        pool, cursor = self.pool()
        config = settings(
            postgres_admin_dsn="postgresql://user:secret@localhost/cammate",
            v2_postgres_min_pool_size=2,
            v2_postgres_max_pool_size=4,
            v2_postgres_connect_timeout=3,
        )
        with patch("core.database.ConnectionPool", return_value=pool) as pool_factory:
            database = PostgresDatabase(config)
            database.open()
            database.check()
            database.close()

        self.assertEqual(pool_factory.call_args.kwargs["min_size"], 2)
        self.assertEqual(pool_factory.call_args.kwargs["max_size"], 4)
        pool.open.assert_called_once_with(wait=True, timeout=3)
        self.assertEqual(cursor.execute.call_count, 2)
        pool.close.assert_called_once()

    def test_connection_errors_are_sanitized_and_pool_closed(self):
        pool, _ = self.pool()
        pool.open.side_effect = psycopg.OperationalError(
            "connection failed for postgresql://user:very-secret@localhost/cammate"
        )
        config = settings(
            postgres_admin_dsn="postgresql://user:very-secret@localhost/cammate",
        )
        with patch("core.database.ConnectionPool", return_value=pool):
            database = PostgresDatabase(config)
            with self.assertRaises(PostgresError) as caught:
                database.open()

        self.assertNotIn("very-secret", str(caught.exception))
        pool.close.assert_called_once()


class PreflightTests(unittest.TestCase):
    def run_preflight(self, **database_behaviour):
        with tempfile.TemporaryDirectory() as folder:
            database = Mock()
            with (
                patch("app.preflight.get_settings", return_value=settings(data_dir=Path(folder))),
                patch("app.preflight.setup_logging"),
                patch("app.preflight.PostgresDatabase", return_value=database),
                patch("app.preflight.storage.prepare", **database_behaviour) as prepare,
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                result = preflight.main()
        return result, prepare, database

    def test_preflight_prepares_the_database_and_closes_it(self):
        result, prepare, database = self.run_preflight(return_value=("0001",))

        self.assertEqual(result, 0)
        prepare.assert_called_once()
        database.close.assert_called_once()

    def test_preflight_fails_closed_when_the_database_is_unavailable(self):
        result, _, database = self.run_preflight(side_effect=PostgresError("PostgreSQL unavailable"))

        self.assertEqual(result, 1)
        database.close.assert_called_once()


class CameraRegistryTests(unittest.TestCase):
    def test_session_lifecycle_is_camera_scoped_and_preserves_history(self):
        registry = CameraRegistry()
        camera_id = uuid4()
        other_camera = uuid4()

        session = registry.start_session(camera_id)
        other = registry.start_session(other_camera)
        with self.assertRaises(CameraSessionError):
            registry.start_session(camera_id)
        with self.assertRaises(CameraSessionError):
            registry.end_session(camera_id, other.session_id)

        ended = registry.end_session(camera_id, session.session_id)
        self.assertEqual(ended.session_id, session.session_id)
        self.assertIsNotNone(ended.ended_at)
        self.assertIsNone(registry.active_session(camera_id))
        self.assertEqual(registry.sessions(camera_id), (ended,))
        self.assertEqual(registry.active_session(other_camera), other)


class EventServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_event_persists_before_live_broadcast(self):
        calls = []

        class Repository:
            async def persist(self, value):
                calls.append(("persist", value.event_id))

            async def get(self, event_id, event_time=None):
                return None

            async def query(self, query: EventQuery):
                return []

        class Broadcaster:
            async def broadcast(self, value):
                calls.append(("broadcast", value["event_id"]))

        value = event()
        await EventService(Repository(), Broadcaster()).publish(value)

        self.assertEqual(calls, [("persist", value.event_id), ("broadcast", str(value.event_id))])

    async def test_persistence_failure_prevents_broadcast_and_surfaces_error(self):
        class Repository:
            async def persist(self, _):
                raise RuntimeError("persistence failed")

            async def get(self, event_id, event_time=None):
                return None

            async def query(self, query: EventQuery):
                return []

        broadcaster = Mock()
        broadcaster.broadcast = Mock()
        with self.assertRaisesRegex(RuntimeError, "persistence failed"):
            await EventService(Repository(), broadcaster).publish(event())
        broadcaster.broadcast.assert_not_called()


class HealthApiTests(unittest.IsolatedAsyncioTestCase):
    async def get_health(self, database):
        app = FastAPI()
        async def viewer():
            return {"sub": "reader"}

        app.include_router(create_health_router(database, viewer), prefix="/api/v1")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/api/v1/health")

    async def test_health_is_protected_and_reports_postgres_readiness(self):
        database = Mock()
        response = await self.get_health(database)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "dependencies": {"postgresql": "ok"}})
        database.check.assert_called_once()

    async def test_health_returns_unavailable_without_leaking_connection_errors(self):
        database = Mock()
        database.check.side_effect = PostgresError("PostgreSQL health check failed.")
        response = await self.get_health(database)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Database is unavailable")

    async def test_health_route_enforces_jwt_role(self):
        auth = JWTAuthenticator(settings(
            v2_auth_enabled=True,
            v2_jwt_secret=SECRET,
            v2_jwt_issuer=ISSUER,
            v2_jwt_audience=AUDIENCE,
        ))
        database = Mock()
        app = FastAPI()
        app.include_router(
            create_health_router(database, auth.require_role(UserRole.VIEWER)),
            prefix="/api/v1",
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            unauthorized = await client.get("/api/v1/health")
            token = jwt.encode(
                {
                    "sub": "reader",
                    "role": "viewer",
                    "iss": ISSUER,
                    "aud": AUDIENCE,
                    "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
                },
                SECRET,
                algorithm="HS256",
            )
            authorized = await client.get(
                "/api/v1/health",
                headers={"Authorization": f"Bearer {token}"},
            )

        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(authorized.status_code, 200)
