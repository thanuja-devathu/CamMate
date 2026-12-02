"""Persist events before best-effort live fanout."""

from typing import Protocol

from app.events import EventEnvelope
from repositories.interfaces import EventRepository


class EventBroadcaster(Protocol):
    async def broadcast(self, event: dict) -> None: ...


class EventService:
    def __init__(self, repository: EventRepository, broadcaster: EventBroadcaster):
        self._repository = repository
        self._broadcaster = broadcaster

    async def publish(self, event: EventEnvelope) -> None:
        await self._repository.persist(event)
        await self._broadcaster.broadcast(event.to_api())

    async def broadcast_committed(self, event: EventEnvelope) -> None:
        """Fan out an event whose persistence was committed with its tracking frame."""
        await self._broadcaster.broadcast(event.to_api())
