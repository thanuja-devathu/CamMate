"""Process-local camera-session registry; persistent inventory belongs to repositories."""

import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from uuid import UUID, uuid4


class CameraSessionError(RuntimeError):
    """The requested camera session transition is invalid."""


@dataclass(frozen=True)
class CameraSession:
    camera_id: UUID
    session_id: UUID
    started_at: datetime
    ended_at: datetime | None = None


class CameraRegistry:
    def __init__(self):
        self._active: dict[UUID, CameraSession] = {}
        self._history: list[CameraSession] = []
        self._lock = threading.RLock()

    def start_session(self, camera_id: UUID, session_id: UUID | None = None) -> CameraSession:
        with self._lock:
            if camera_id in self._active:
                raise CameraSessionError(f"Camera {camera_id} already has an active session")
            session = CameraSession(
                camera_id=camera_id,
                session_id=session_id or uuid4(),
                started_at=datetime.now(timezone.utc),
            )
            self._active[camera_id] = session
            return session

    def end_session(self, camera_id: UUID, session_id: UUID) -> CameraSession:
        with self._lock:
            active = self._active.get(camera_id)
            if active is None or active.session_id != session_id:
                raise CameraSessionError("No matching active camera session")
            ended = replace(active, ended_at=datetime.now(timezone.utc))
            del self._active[camera_id]
            self._history.append(ended)
            return ended

    def active_session(self, camera_id: UUID) -> CameraSession | None:
        with self._lock:
            return self._active.get(camera_id)

    def sessions(self, camera_id: UUID | None = None) -> tuple[CameraSession, ...]:
        with self._lock:
            values = (*self._history, *self._active.values())
            if camera_id is not None:
                values = tuple(session for session in values if session.camera_id == camera_id)
            return tuple(values)
