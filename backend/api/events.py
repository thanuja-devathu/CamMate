"""Authenticated event query endpoints."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from app.events import EventType
from core.auth import JWTAuthenticator, Principal, UserRole
from core.event_access import allowed_event_types, event_view
from repositories.interfaces import EventQuery, EventRepository
from repositories.postgres_events import EventRepositoryError


def create_events_router(repository: EventRepository, authenticator: JWTAuthenticator) -> APIRouter:
    router = APIRouter()
    require_viewer = authenticator.require_role(UserRole.VIEWER)

    def build_query(
        camera_id: UUID | None,
        session_id: UUID | None,
        event_type: EventType | None,
        start_time: datetime | None,
        end_time: datetime | None,
        page: int,
        size: int,
        principal: Principal,
    ) -> EventQuery:
        allowed = allowed_event_types(principal.role)
        if event_type is not None and event_type not in allowed:
            raise HTTPException(status_code=403, detail="Insufficient role for this event type")
        try:
            return EventQuery(
                camera_id=camera_id,
                session_id=session_id,
                event_type=event_type,
                event_types=allowed if event_type is None else (),
                start_time=start_time,
                end_time=end_time,
                limit=size,
                offset=(page - 1) * size,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    async def query_response(query: EventQuery, page: int, size: int, principal: Principal):
        try:
            events = await repository.query(query)
        except EventRepositoryError as error:
            raise HTTPException(status_code=503, detail="Event store is unavailable") from error
        return {
            "items": [
                visible for event in events
                if (visible := event_view(event.to_api(), principal.role)) is not None
            ],
            "page": page,
            "size": size,
        }

    @router.get("/events")
    async def list_events(
        camera_id: UUID | None = None,
        session_id: UUID | None = None,
        event_type: EventType | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        page: int = Query(1, ge=1, le=1_000_000),
        size: int = Query(50, ge=1, le=100),
        principal: Principal = Depends(require_viewer),
    ):
        query = build_query(camera_id, session_id, event_type, start_time, end_time, page, size, principal)
        return await query_response(query, page, size, principal)

    @router.get("/events/timeline")
    async def event_timeline(
        camera_id: UUID | None = None,
        session_id: UUID | None = None,
        event_type: EventType | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        page: int = Query(1, ge=1, le=1_000_000),
        size: int = Query(50, ge=1, le=100),
        principal: Principal = Depends(require_viewer),
    ):
        query = build_query(camera_id, session_id, event_type, start_time, end_time, page, size, principal)
        return await query_response(query, page, size, principal)

    @router.get("/events/{event_id}")
    async def get_event(
        event_id: UUID,
        event_time: datetime | None = None,
        principal: Principal = Depends(require_viewer),
    ):
        if event_time is not None and (event_time.tzinfo is None or event_time.utcoffset() is None):
            raise HTTPException(status_code=422, detail="event_time must include a timezone")
        try:
            event = await repository.get(event_id, event_time)
        except EventRepositoryError as error:
            raise HTTPException(status_code=503, detail="Event store is unavailable") from error
        visible = event_view(event.to_api(), principal.role) if event is not None else None
        if visible is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return visible

    return router
