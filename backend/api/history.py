"""Authenticated read APIs for tracks, occupancy, and alert history."""

from datetime import datetime, timedelta, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from core.auth import JWTAuthenticator, Principal, UserRole
from repositories.interfaces import (
    AlertQuery,
    AlertRepository,
    OccupancyQuery,
    OccupancyRepository,
    OccupancyTrendQuery,
    SummaryQuery,
    SummaryRepository,
    TrackQuery,
    TrackRepository,
)
from repositories.postgres_alerts import AlertRepositoryError
from repositories.postgres_summaries import SummaryRepositoryError
from repositories.postgres_tracking import TrackingRepositoryError
from services.tracking.models import TrackIdentity
from services.history.summary import SummaryGenerationError, SummaryService
from services.history.models import AlertRecord
from services.history.analysis_status import AnalysisStatusRepository
from app.ollama_client import OllamaError
from app.events import EventType
from repositories.interfaces import RepositoryError


class DemoSummaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: UUID
    start_time: datetime
    end_time: datetime


def create_history_router(
    track_repository: TrackRepository,
    occupancy_repository: OccupancyRepository,
    alert_repository: AlertRepository,
    authenticator: JWTAuthenticator,
    summary_repository: SummaryRepository | None = None,
    manual_summary_service: SummaryService | None = None,
    analysis_repository: AnalysisStatusRepository | None = None,
) -> APIRouter:
    router = APIRouter(dependencies=[Depends(authenticator.require_role(UserRole.VIEWER))])
    require_viewer = authenticator.require_role(UserRole.VIEWER)
    require_operator = authenticator.require_role(UserRole.OPERATOR)
    require_admin = authenticator.require_role(UserRole.ADMIN)

    if analysis_repository is not None:
        @router.get("/analysis-status", dependencies=[Depends(require_admin)])
        async def list_analysis_status(
            camera_id: UUID,
            start_time: datetime,
            end_time: datetime,
            session_id: UUID | None = None,
            limit: int = Query(100, ge=1, le=1000),
        ):
            try:
                records = await analysis_repository.query(start_time, end_time, camera_id, session_id, limit)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            except RepositoryError as error:
                raise HTTPException(status_code=503, detail="Analysis status is unavailable") from error
            return {"items": [record.to_fact() for record in records]}

    @router.get("/tracks", dependencies=[Depends(require_operator)])
    async def list_tracks(
        camera_id: UUID,
        session_id: UUID | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        page: int = Query(1, ge=1, le=1_000_000),
        size: int = Query(100, ge=1, le=1000),
    ):
        try:
            query = TrackQuery(
                camera_id=camera_id,
                session_id=session_id,
                start_time=start_time,
                end_time=end_time,
                limit=size,
                offset=(page - 1) * size,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        try:
            tracks = await track_repository.query_tracks(query)
        except TrackingRepositoryError as error:
            raise HTTPException(status_code=503, detail="Tracking history is unavailable") from error
        return {
            "items": [
                {
                    "camera_id": str(track.identity.camera_id),
                    "session_id": str(track.identity.session_id),
                    "track_id": track.identity.track_id,
                    "started_at": _iso(track.started_at),
                    "last_seen": _iso(track.last_seen),
                    "ended_at": _iso(track.ended_at) if track.ended_at is not None else None,
                }
                for track in tracks
            ],
            "page": page,
            "size": size,
        }

    @router.get("/tracks/{track_id}", dependencies=[Depends(require_operator)])
    async def get_track(track_id: int, camera_id: UUID, session_id: UUID):
        if track_id < 1:
            raise HTTPException(status_code=422, detail="track_id must be positive")
        try:
            track = await track_repository.get_track(TrackIdentity(camera_id, session_id, track_id))
        except TrackingRepositoryError as error:
            raise HTTPException(status_code=503, detail="Tracking history is unavailable") from error
        if track is None:
            raise HTTPException(status_code=404, detail="Track not found")
        return {
            "camera_id": str(track.identity.camera_id),
            "session_id": str(track.identity.session_id),
            "track_id": track.identity.track_id,
            "started_at": _iso(track.started_at),
            "last_seen": _iso(track.last_seen),
            "ended_at": _iso(track.ended_at) if track.ended_at is not None else None,
        }

    @router.get("/occupancy/history", dependencies=[Depends(require_operator)])
    @router.get("/occupancy", dependencies=[Depends(require_operator)])
    async def list_occupancy(
        camera_id: UUID | None = None,
        zone_id: UUID | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        page: int = Query(1, ge=1, le=1_000_000),
        size: int = Query(100, ge=1, le=1000),
    ):
        try:
            query = OccupancyQuery(
                camera_id=camera_id,
                zone_id=zone_id,
                start_time=start_time,
                end_time=end_time,
                limit=size,
                offset=(page - 1) * size,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        try:
            snapshots = await occupancy_repository.query_snapshots(query)
        except TrackingRepositoryError as error:
            raise HTTPException(status_code=503, detail="Occupancy history is unavailable") from error
        return {"items": [_occupancy_item(item) for item in snapshots], "page": page, "size": size}

    @router.get("/occupancy/current")
    async def current_occupancy(camera_id: UUID | None = None):
        try:
            snapshots = await occupancy_repository.current_snapshots(camera_id)
        except TrackingRepositoryError as error:
            raise HTTPException(status_code=503, detail="Occupancy history is unavailable") from error
        return {
            "items": [_occupancy_item(item) for item in snapshots],
            "as_of": _iso(datetime.now(timezone.utc)),
        }

    @router.get("/occupancy/trends", dependencies=[Depends(require_operator)])
    async def occupancy_trends(
        start_time: datetime,
        end_time: datetime,
        camera_id: UUID | None = None,
        zone_id: UUID | None = None,
        bucket_minutes: int = Query(15, ge=1, le=1440),
        page: int = Query(1, ge=1, le=1_000_000),
        size: int = Query(100, ge=1, le=1000),
    ):
        try:
            query = OccupancyTrendQuery(
                start_time=start_time,
                end_time=end_time,
                camera_id=camera_id,
                zone_id=zone_id,
                bucket_minutes=bucket_minutes,
                limit=size,
                offset=(page - 1) * size,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        try:
            points = await occupancy_repository.query_trends(query)
        except TrackingRepositoryError as error:
            raise HTTPException(status_code=503, detail="Occupancy trends are unavailable") from error
        return {
            "items": [_trend_item(item) for item in points],
            "page": page,
            "size": size,
            "bucket_minutes": bucket_minutes,
        }

    @router.get("/alerts")
    async def list_alerts(
        camera_id: UUID | None = None,
        status: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        page: int = Query(1, ge=1, le=1_000_000),
        size: int = Query(100, ge=1, le=1000),
        principal: Principal = Depends(require_viewer),
    ):
        try:
            query = AlertQuery(
                camera_id=camera_id,
                status=status,
                start_time=start_time,
                end_time=end_time,
                limit=size,
                offset=(page - 1) * size,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        try:
            alerts = await alert_repository.query_alerts(query)
        except AlertRepositoryError as error:
            raise HTTPException(status_code=503, detail="Alert history is unavailable") from error
        return {
            "items": [
                _alert_item(alert, principal.role)
                for alert in alerts
            ],
            "page": page,
            "size": size,
        }

    @router.post("/alerts/{alert_id}/acknowledge", dependencies=[Depends(require_operator)])
    async def acknowledge_alert(alert_id: UUID):
        try:
            changed = await alert_repository.acknowledge_alert(alert_id)
        except AlertRepositoryError as error:
            raise HTTPException(status_code=503, detail="Alert update is unavailable") from error
        if not changed:
            raise HTTPException(status_code=409, detail="Alert not found or no longer open")
        return {"status": "acknowledged"}

    @router.post("/alerts/{alert_id}/resolve", dependencies=[Depends(require_operator)])
    async def resolve_alert(alert_id: UUID):
        try:
            changed = await alert_repository.resolve_alert(alert_id, datetime.now(timezone.utc))
        except AlertRepositoryError as error:
            raise HTTPException(status_code=503, detail="Alert update is unavailable") from error
        if not changed:
            raise HTTPException(status_code=409, detail="Alert not found or already resolved")
        return {"status": "resolved"}

    if summary_repository is not None:
        if manual_summary_service is not None:
            @router.post("/summaries/generate", dependencies=[Depends(require_admin)])
            async def generate_demo_summary(request: DemoSummaryRequest):
                start, end = request.start_time, request.end_time
                if (start.tzinfo is None or start.utcoffset() is None or
                        end.tzinfo is None or end.utcoffset() is None or
                        end <= start or end - start > timedelta(hours=1)):
                    raise HTTPException(status_code=422, detail="A timezone-aware window of at most one hour is required")
                try:
                    summary = await manual_summary_service.generate_period(
                        "hourly", start, end, request.camera_id,
                    )
                except SummaryGenerationError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error
                except (RepositoryError, OllamaError) as error:
                    raise HTTPException(status_code=503, detail="Summary generation is unavailable") from error
                return summary.to_api()

        async def query_summaries(period_type, start_time, end_time, camera_id, page, size):
            try:
                query = SummaryQuery(
                    period_type=period_type,
                    start_time=start_time,
                    end_time=end_time,
                    camera_id=camera_id,
                    limit=size,
                    offset=(page - 1) * size,
                )
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            try:
                summaries = await summary_repository.query_summaries(query)
            except SummaryRepositoryError as error:
                raise HTTPException(status_code=503, detail="Summaries are unavailable") from error
            return {"items": [summary.to_api() for summary in summaries], "page": page, "size": size}

        @router.get("/summaries/hourly", dependencies=[Depends(require_admin)])
        async def hourly_summaries(
            start_time: datetime,
            end_time: datetime,
            camera_id: UUID | None = None,
            page: int = Query(1, ge=1, le=1_000_000),
            size: int = Query(100, ge=1, le=1000),
        ):
            return await query_summaries("hourly", start_time, end_time, camera_id, page, size)

        @router.get("/summaries/daily", dependencies=[Depends(require_admin)])
        async def daily_summaries(
            start_time: datetime,
            end_time: datetime,
            camera_id: UUID | None = None,
            page: int = Query(1, ge=1, le=1_000_000),
            size: int = Query(100, ge=1, le=1000),
        ):
            return await query_summaries("daily", start_time, end_time, camera_id, page, size)

        @router.get("/summaries/weekly", dependencies=[Depends(require_admin)])
        async def weekly_summaries(
            start_time: datetime,
            end_time: datetime,
            camera_id: UUID | None = None,
            page: int = Query(1, ge=1, le=1_000_000),
            size: int = Query(100, ge=1, le=1000),
        ):
            return await query_summaries("weekly", start_time, end_time, camera_id, page, size)

    return router


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _alert_item(alert: AlertRecord, role: UserRole) -> dict:
    if role is UserRole.ADMIN:
        item = alert.to_api()
    else:
        item = {
            "event_time": _iso(alert.event_time),
            "camera_id": str(alert.camera_id) if alert.camera_id is not None else None,
            "status": alert.status,
        }
        if role is UserRole.OPERATOR:
            item["alert_id"] = str(alert.alert_id)
            if alert.severity in {"low", "medium", "high", "critical"}:
                item["severity"] = alert.severity
            safe_types = {kind.value for kind in EventType} - {
                EventType.FACE_MATCHED.value, EventType.UNKNOWN_FACE.value,
            }
            if alert.event_type in safe_types:
                item["event_type"] = alert.event_type
                item["session_id"] = str(alert.session_id) if alert.session_id else None
                if alert.event_verification in ("unverified", "confirmed"):
                    item["verification"] = alert.event_verification
    if alert.metadata.get("source") == "VLM_SEMANTIC_WEAPON_ANALYSIS":
        item["external_delivery"] = "not_sent"
    return item


def _occupancy_item(item) -> dict:
    return {
        "occupancy_id": str(item.occupancy_id),
        "camera_id": str(item.camera_id),
        "session_id": str(item.session_id),
        "zone_id": str(item.zone_id),
        "timestamp": _iso(item.event_time),
        "created_at": _iso(item.created_at),
        "occupancy_count": item.occupancy_count,
        "entries_count": item.entries_count,
        "exits_count": item.exits_count,
    }


def _trend_item(item) -> dict:
    return {
        "camera_id": str(item.camera_id),
        "session_id": str(item.session_id),
        "zone_id": str(item.zone_id),
        "bucket_start": _iso(item.bucket_start),
        "sampled_at": _iso(item.sampled_at),
        "occupancy_count": item.occupancy_count,
        "entries_count": item.entries_count,
        "exits_count": item.exits_count,
    }
