import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import jwt
from fastapi import FastAPI

from app.config import Settings
from core.auth import JWTAuthenticator
from repositories.postgres_alerts import AlertRepositoryError
from repositories.postgres_summaries import SummaryRepositoryError
from repositories.postgres_tracking import TrackingRepositoryError
from services.history.models import AlertRecord
from services.history.models import SummaryRecord
from services.history.analysis_status import AnalysisStatus
from services.history.summary import SummaryGenerationError
from app.ollama_client import OllamaError
from services.tracking.models import OccupancySnapshot, OccupancyTrendPoint, TrackIdentity, TrackRecord
from api.history import create_history_router


UTC = timezone.utc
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
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        SECRET,
        algorithm="HS256",
    )


class HistoryApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        settings = Settings(
            _env_file=None,
            v2_auth_enabled=True,
            v2_jwt_secret=SECRET,
            v2_jwt_issuer=ISSUER,
            v2_jwt_audience=AUDIENCE,
        )
        self.auth = JWTAuthenticator(settings)
        self.tracks = AsyncMock()
        self.occupancy = AsyncMock()
        self.alerts = AsyncMock()
        self.summaries = AsyncMock()
        self.analysis = AsyncMock()
        self.camera_id = uuid4()
        self.session_id = uuid4()
        start = datetime(2026, 11, 28, tzinfo=UTC)
        self.analysis.query.return_value = [AnalysisStatus.make(
            self.camera_id, self.session_id, "face_analysis", "test",
            status="QUALITY_REJECTED", started_at=start, completed_at=start,
            frames_attempted=1, frames_processed=1,
        )]
        identity = TrackIdentity(self.camera_id, self.session_id, 5)
        track = TrackRecord(identity, start, start)
        snapshot = OccupancySnapshot(uuid4(), self.camera_id, self.session_id, uuid4(), start, start, 2, 3, 1)
        self.tracks.query_tracks.return_value = [track]
        self.tracks.get_track.return_value = track
        self.occupancy.query_snapshots.return_value = [snapshot]
        self.occupancy.current_snapshots.return_value = [snapshot]
        self.occupancy.query_trends.return_value = [
            OccupancyTrendPoint(
                self.camera_id,
                self.session_id,
                snapshot.zone_id,
                start,
                start,
                2,
                3,
                1,
            )
        ]
        self.alerts.query_alerts.return_value = [
            AlertRecord(
                alert_id=uuid4(),
                event_time=start,
                created_at=start,
                resolved_at=None,
                rule_id=None,
                event_id=uuid4(),
                event_event_time=start,
                status="open",
                camera_id=self.camera_id,
            )
        ]
        self.summaries.query_summaries.return_value = [
            SummaryRecord(
                summary_id=uuid4(),
                camera_id=self.camera_id,
                period_type="hourly",
                start_time=start,
                end_time=start + timedelta(hours=1),
                summary_text="Two people entered.",
                generated_at=start + timedelta(hours=1),
            )
        ]
        self.app = FastAPI()
        self.app.include_router(
            create_history_router(
                self.tracks, self.occupancy, self.alerts, self.auth, self.summaries,
                analysis_repository=self.analysis,
            ),
            prefix="/api/v1",
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_analysis_status_is_admin_only(self):
        params = {
            "camera_id": str(self.camera_id),
            "start_time": "2026-11-28T00:00:00Z",
            "end_time": "2026-11-29T00:00:00Z",
        }
        self.assertEqual((await self.client.get("/api/v1/analysis-status", params=params)).status_code, 401)
        for role in ("viewer", "operator"):
            response = await self.client.get("/api/v1/analysis-status", params=params, headers={
                "Authorization": f"Bearer {token(role)}",
            })
            self.assertEqual(response.status_code, 403)
        response = await self.client.get("/api/v1/analysis-status", params=params, headers={
            "Authorization": f"Bearer {token('admin')}",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["items"][0]["status"], "QUALITY_REJECTED")

    async def test_history_endpoints_require_auth_and_return_scoped_records(self):
        headers = {"Authorization": f"Bearer {token('operator')}"}
        tracks = await self.client.get(
            "/api/v1/tracks",
            params={"camera_id": str(self.camera_id), "session_id": str(self.session_id)},
            headers=headers,
        )
        occupancy = await self.client.get(
            "/api/v1/occupancy",
            params={"camera_id": str(self.camera_id)},
            headers=headers,
        )
        alerts = await self.client.get("/api/v1/alerts", headers=headers)
        current = await self.client.get(
            "/api/v1/occupancy/current",
            params={"camera_id": str(self.camera_id)},
            headers=headers,
        )
        track = await self.client.get(
            f"/api/v1/tracks/5?camera_id={self.camera_id}&session_id={self.session_id}",
            headers=headers,
        )

        self.assertEqual(tracks.status_code, 200)
        self.assertEqual(tracks.json()["items"][0]["track_id"], 5)
        self.assertEqual(tracks.json()["items"][0]["camera_id"], str(self.camera_id))
        self.assertEqual(occupancy.json()["items"][0]["occupancy_count"], 2)
        self.assertEqual(current.json()["items"][0]["occupancy_count"], 2)
        self.assertEqual(alerts.json()["items"][0]["camera_id"], str(self.camera_id))
        self.assertEqual(track.json()["track_id"], 5)
        self.assertEqual(self.tracks.query_tracks.await_args.args[0].session_id, self.session_id)
        self.assertEqual((await self.client.get("/api/v1/alerts")).status_code, 401)

    async def test_alert_actions_are_operator_or_admin_only(self):
        alert_id = self.alerts.query_alerts.return_value[0].alert_id
        self.alerts.acknowledge_alert.return_value = True
        self.alerts.resolve_alert.return_value = True
        for action in ("acknowledge", "resolve"):
            path = f"/api/v1/alerts/{alert_id}/{action}"
            self.assertEqual((await self.client.post(path)).status_code, 401)
            self.assertEqual((await self.client.post(path, headers={
                "Authorization": f"Bearer {token('viewer')}"
            })).status_code, 403)
            for role in ("operator", "admin"):
                self.assertEqual((await self.client.post(path, headers={
                    "Authorization": f"Bearer {token(role)}"
                })).status_code, 200)
        self.alerts.acknowledge_alert.return_value = False
        response = await self.client.post(f"/api/v1/alerts/{alert_id}/acknowledge", headers={
            "Authorization": f"Bearer {token('operator')}"
        })
        self.assertEqual(response.status_code, 409)

    async def test_non_admin_alert_views_never_expose_face_event_details(self):
        alert = self.alerts.query_alerts.return_value[0]
        self.alerts.query_alerts.return_value = [replace(
            alert, event_type="FACE_MATCHED", session_id=self.session_id,
            event_description="private face identifier", event_snapshot_path="/private/face",
            event_verification="confirmed", metadata={"face_id": "private identifier"},
        )]
        for role in ("viewer", "operator"):
            response = await self.client.get("/api/v1/alerts", headers={
                "Authorization": f"Bearer {token(role)}"
            })
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("private", response.text)
            self.assertNotIn("FACE_MATCHED", response.text)
            self.assertNotIn(str(alert.event_id), response.text)
        self.assertNotIn("alert_id", (await self.client.get("/api/v1/alerts", headers={
            "Authorization": f"Bearer {token('viewer')}"
        })).json()["items"][0])

    async def test_manual_summary_requires_admin_and_valid_bounded_window(self):
        manual = AsyncMock()
        manual.generate_period.return_value = self.summaries.query_summaries.return_value[0]
        app = FastAPI()
        app.include_router(create_history_router(self.tracks, self.occupancy, self.alerts, self.auth,
                                                 self.summaries, manual), prefix="/api/v1")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            body = {"camera_id": str(self.camera_id), "start_time": "2026-11-28T00:00:00Z",
                    "end_time": "2026-11-28T00:30:00Z"}
            self.assertEqual((await client.post("/api/v1/summaries/generate", json=body)).status_code, 401)
            for role in ("viewer", "operator"):
                response = await client.post("/api/v1/summaries/generate", json=body,
                                             headers={"Authorization": f"Bearer {token(role)}"})
                self.assertEqual(response.status_code, 403)
            headers = {"Authorization": f"Bearer {token('admin')}"}
            response = await client.post("/api/v1/summaries/generate", json=body, headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["summary_text"], "Two people entered.")
            self.assertEqual(manual.generate_period.await_args.args[0], "hourly")
            for bad_end in ("2026-11-28T02:00:00Z", "2026-11-27T23:00:00Z", "2026-11-28T00:30:00"):
                response = await client.post("/api/v1/summaries/generate",
                                             json={**body, "end_time": bad_end}, headers=headers)
                self.assertEqual(response.status_code, 422)
            manual.generate_period.side_effect = OllamaError("model unavailable")
            response = await client.post("/api/v1/summaries/generate", json=body, headers=headers)
            self.assertEqual(response.status_code, 503)
            manual.generate_period.side_effect = SummaryGenerationError("bad window")
            response = await client.post("/api/v1/summaries/generate", json=body, headers=headers)
            self.assertEqual(response.status_code, 422)

    async def test_manual_summary_route_is_absent_by_default(self):
        response = await self.client.post("/api/v1/summaries/generate", json={},
                                          headers={"Authorization": f"Bearer {token('admin')}"})
        self.assertEqual(response.status_code, 404)

    async def test_invalid_filters_and_store_failures_are_explicit(self):
        headers = {"Authorization": f"Bearer {token('operator')}"}
        invalid_time = await self.client.get(
            "/api/v1/occupancy",
            params={"camera_id": str(self.camera_id), "start_time": "2026-11-28T00:00:00"},
            headers=headers,
        )
        invalid_status = await self.client.get(
            "/api/v1/alerts",
            params={"status": "unknown"},
            headers=headers,
        )
        self.assertEqual(invalid_time.status_code, 422)
        self.assertEqual(invalid_status.status_code, 422)

        self.tracks.query_tracks.side_effect = TrackingRepositoryError("PostgreSQL unavailable")
        unavailable_tracks = await self.client.get(
            "/api/v1/tracks",
            params={"camera_id": str(self.camera_id)},
            headers=headers,
        )
        self.alerts.query_alerts.side_effect = AlertRepositoryError("PostgreSQL unavailable")
        unavailable_alerts = await self.client.get("/api/v1/alerts", headers=headers)
        self.assertEqual(unavailable_tracks.status_code, 503)
        self.assertEqual(unavailable_alerts.status_code, 503)

    async def test_trend_and_summary_endpoints_return_repository_facts(self):
        headers = {"Authorization": f"Bearer {token('admin')}"}
        start = datetime(2026, 11, 28, tzinfo=UTC)
        trends = await self.client.get(
            "/api/v1/occupancy/trends",
            params={
                "start_time": start.isoformat(),
                "end_time": (start + timedelta(hours=2)).isoformat(),
                "camera_id": str(self.camera_id),
                "bucket_minutes": 30,
            },
            headers=headers,
        )
        summaries = await self.client.get(
            "/api/v1/summaries/hourly",
            params={
                "start_time": start.isoformat(),
                "end_time": (start + timedelta(days=1)).isoformat(),
                "camera_id": str(self.camera_id),
            },
            headers=headers,
        )

        self.assertEqual(trends.status_code, 200)
        self.assertEqual(trends.json()["items"][0]["occupancy_count"], 2)
        self.assertEqual(trends.json()["bucket_minutes"], 30)
        trend_query = self.occupancy.query_trends.await_args.args[0]
        self.assertEqual(trend_query.camera_id, self.camera_id)
        self.assertEqual(trend_query.bucket_minutes, 30)
        self.assertEqual(summaries.status_code, 200)
        self.assertEqual(summaries.json()["items"][0]["summary_text"], "Two people entered.")
        self.assertEqual(self.summaries.query_summaries.await_args.args[0].period_type, "hourly")
        for period in ("daily", "weekly"):
            response = await self.client.get(
                f"/api/v1/summaries/{period}",
                params={
                    "start_time": start.isoformat(),
                    "end_time": (start + timedelta(days=7)).isoformat(),
                },
                headers=headers,
            )
            self.assertEqual(response.status_code, 200)
        requested_periods = [
            call.args[0].period_type for call in self.summaries.query_summaries.await_args_list
        ]
        self.assertEqual(requested_periods, ["hourly", "daily", "weekly"])
        self.summaries.query_summaries.side_effect = SummaryRepositoryError("PostgreSQL unavailable")
        unavailable = await self.client.get(
            "/api/v1/summaries/daily",
            params={
                "start_time": start.isoformat(),
                "end_time": (start + timedelta(days=1)).isoformat(),
            },
            headers=headers,
        )
        self.assertEqual(unavailable.status_code, 503)

    async def test_trends_reject_naive_timestamps_and_surface_repository_errors(self):
        headers = {"Authorization": f"Bearer {token('operator')}"}
        invalid = await self.client.get(
            "/api/v1/occupancy/trends",
            params={
                "start_time": "2026-11-28T00:00:00",
                "end_time": "2026-11-29T00:00:00Z",
            },
            headers=headers,
        )
        self.occupancy.query_trends.side_effect = TrackingRepositoryError("PostgreSQL unavailable")
        unavailable = await self.client.get(
            "/api/v1/occupancy/trends",
            params={
                "start_time": "2026-11-28T00:00:00Z",
                "end_time": "2026-11-29T00:00:00Z",
            },
            headers=headers,
        )

        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(unavailable.status_code, 503)


if __name__ == "__main__":
    unittest.main()
