"""Opt-in face enrollment and event generation over PostgreSQL repositories."""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable, ParamSpec, Protocol, TypeVar
from uuid import UUID, uuid4, uuid5

import numpy as np

from app.events import EventEnvelope, EventType
from services.events.service import EventService
from services.faces.insightface_backend import FaceInferenceBackend
from services.faces.models import (
    FaceEnrollmentError,
    FaceMatchRecord,
    FaceCandidate,
    FaceProfile,
    FaceRecognitionError,
)
from services.faces.quality import FaceQualityGate
from services.tracking.models import utc_timestamp

log = logging.getLogger("faces")
EMBEDDING_DIMENSION = 512
P = ParamSpec("P")
T = TypeVar("T")


class FaceInferenceCall(Protocol):
    def __call__(self, func: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> Awaitable[T]: ...


@dataclass
class FaceFrameDiagnostics:
    detected: int = 0
    quality_rejected: int = 0
    accepted: int = 0
    matches: int = 0
    enrolled_profiles: int | None = None


class FaceEnrollmentRepository(Protocol):
    async def enroll_face(
        self,
        profile: FaceProfile,
        consented_by: str,
        consent_confirmed_at: datetime,
    ) -> None: ...

    async def list_faces(self, camera_id: UUID | None = None) -> list[FaceProfile]: ...

    async def list_embeddings(self, model_name: str, model_version: str, camera_id: UUID) -> list[FaceProfile]: ...

    async def persist_match(self, match: FaceMatchRecord, event: EventEnvelope) -> bool: ...

    async def delete_face(self, face_id: UUID) -> bool: ...


class FaceRecognitionService:
    def __init__(
        self,
        backend: FaceInferenceBackend,
        quality_gate: FaceQualityGate,
        repository: FaceEnrollmentRepository,
        event_service: EventService,
        activation_time: datetime,
        match_threshold: float,
        event_cooldown_seconds: float,
        profile_cache_seconds: float = 10.0,
        inference_call: FaceInferenceCall | None = None,
    ):
        if not 0 <= match_threshold <= 1:
            raise ValueError("match_threshold must be between 0 and 1")
        if event_cooldown_seconds < 0 or profile_cache_seconds < 0:
            raise ValueError("face cooldown and cache durations cannot be negative")
        self._backend = backend
        self._quality = quality_gate
        self._repository = repository
        self._events = event_service
        self._activation_time = utc_timestamp(activation_time, "activation_time")
        self._match_threshold = match_threshold
        self._cooldown = event_cooldown_seconds
        self._profile_cache_seconds = profile_cache_seconds
        self._profiles: dict[UUID, tuple[float, tuple[FaceProfile, ...]]] = {}
        self._profile_lock = asyncio.Lock()
        self._inference_lock = asyncio.Lock()
        self._last_event_by_key: dict[str, float] = {}
        self._inference_call = inference_call or asyncio.to_thread

    @property
    def backend(self) -> FaceInferenceBackend:
        return self._backend

    async def prepare_frame(self, frame: np.ndarray) -> list[dict]:
        """Serializable, side-effect-free face inference for a durable frame component."""
        candidates = await self._detect(frame)
        prepared = []
        for candidate in candidates:
            quality = self._quality.evaluate(frame, candidate)
            embedding = _normalize_embedding(await self._embed(frame, candidate)) if quality.accepted else None
            prepared.append({
                "bbox": list(candidate.bbox), "detection_score": candidate.detection_score,
                "landmarks": candidate.landmarks.tolist(),
                "embedding": embedding.tolist() if embedding is not None else None,
            })
        return prepared

    async def enroll(
        self,
        frame: np.ndarray,
        person_name: str,
        consent_confirmed: bool,
        consented_by: str,
        camera_id: UUID | None = None,
    ) -> FaceProfile:
        person_name = person_name.strip()
        if not person_name or len(person_name) > 160:
            raise FaceEnrollmentError("person_name must contain 1 to 160 characters.")
        if not consent_confirmed:
            raise FaceEnrollmentError("Explicit confirmation of enrollment consent is required.")
        if not consented_by.strip():
            raise FaceEnrollmentError("An authenticated enrollment actor is required.")
        created_at = datetime.now(timezone.utc)
        if created_at < self._activation_time:
            raise FaceEnrollmentError("Face enrollment is before the configured activation time.")
        candidates = await self._detect(frame)
        if len(candidates) != 1:
            raise FaceEnrollmentError("Enrollment requires an image containing exactly one detected face.")
        candidate = candidates[0]
        quality = self._quality.evaluate(frame, candidate)
        if not quality.accepted:
            raise FaceEnrollmentError("Enrollment face failed quality checks: " + ", ".join(quality.reasons))
        embedding = _normalize_embedding(await self._embed(frame, candidate))
        profile = FaceProfile(
            face_id=uuid4(),
            camera_id=camera_id,
            person_name=person_name,
            embedding=embedding.astype("<f4", copy=False).tobytes(),
            embedding_model=self._backend.model_name,
            model_version=self._backend.model_version,
            created_at=created_at,
        )
        await self._repository.enroll_face(profile, consented_by, profile.created_at)
        await self._invalidate_profiles()
        return profile

    async def list_faces(self, camera_id: UUID | None = None) -> list[FaceProfile]:
        return await self._repository.list_faces(camera_id)

    async def delete_face(self, face_id: UUID) -> bool:
        deleted = await self._repository.delete_face(face_id)
        if deleted:
            await self._invalidate_profiles()
        return deleted

    async def process_frame(
        self,
        camera_id: UUID,
        session_id: UUID,
        frame: np.ndarray,
        event_time: datetime,
        diagnostics: FaceFrameDiagnostics | None = None,
        *,
        prepared: list[dict] | None = None,
        correlation_id: int | None = None,
    ) -> tuple[EventEnvelope, ...]:
        event_time = utc_timestamp(event_time, "event_time")
        if event_time < self._activation_time:
            return ()
        candidates = (await self._detect(frame) if prepared is None else [
            FaceCandidate(tuple(value["bbox"]), value["detection_score"],
                          np.asarray(value["landmarks"], dtype=np.float32)) for value in prepared
        ])
        if diagnostics is not None:
            diagnostics.detected = len(candidates)
        if not candidates:
            return ()
        profiles: tuple[FaceProfile, ...] | None = None
        emitted: list[EventEnvelope] = []
        for index, candidate in enumerate(candidates):
            quality = self._quality.evaluate(frame, candidate)
            if not quality.accepted:
                if diagnostics is not None:
                    diagnostics.quality_rejected += 1
                continue
            if diagnostics is not None:
                diagnostics.accepted += 1
            if profiles is None:
                profiles = await self._load_profiles(camera_id)
                if diagnostics is not None:
                    diagnostics.enrolled_profiles = len(profiles)
            embedding = _normalize_embedding(
                await self._embed(frame, candidate) if prepared is None else
                np.asarray(prepared[index]["embedding"], dtype=np.float32))
            best_profile, best_score = _best_match(
                embedding,
                profiles,
                self._backend.model_name,
                self._backend.model_version,
            )
            if best_profile is not None and best_score >= self._match_threshold:
                if diagnostics is not None:
                    diagnostics.matches += 1
                cooldown_key = f"known:{camera_id}:{session_id}:{best_profile.face_id}"
                if self._cooling_down(cooldown_key):
                    continue
                event = EventEnvelope(
                    event_id=(uuid4() if correlation_id is None else
                              uuid5(session_id, f"frame:{correlation_id}:known:{best_profile.face_id}")),
                    event_type=EventType.FACE_MATCHED,
                    camera_id=camera_id,
                    session_id=session_id,
                    event_time=event_time,
                    created_at=datetime.now(timezone.utc),
                    confidence=min(1.0, max(0.0, best_score)),
                    face_id=str(best_profile.face_id),
                    match_score=best_score,
                    embedding_model=self._backend.model_name,
                    model_version=self._backend.model_version,
                    quality=quality.metrics,
                )
                persisted = await self._repository.persist_match(
                    FaceMatchRecord(
                        match_id=event.event_id,
                        face_id=best_profile.face_id,
                        camera_id=camera_id,
                        session_id=session_id,
                        event_time=event_time,
                        created_at=event.created_at,
                        confidence=min(1.0, max(0.0, best_score)),
                        embedding_model=self._backend.model_name,
                        model_version=self._backend.model_version,
                        quality=quality.metrics,
                    ),
                    event,
                )
                if persisted:
                    self._mark_emitted(cooldown_key)
                    await self._events.broadcast_committed(event)
                    emitted.append(event)
            else:
                cooldown_key = _unknown_cooldown_key(camera_id, session_id, candidate, frame.shape[1], frame.shape[0])
                if self._cooling_down(cooldown_key):
                    continue
                event = EventEnvelope(
                    event_id=(uuid4() if correlation_id is None else
                              uuid5(session_id, f"frame:{correlation_id}:unknown:{index}")),
                    event_type=EventType.UNKNOWN_FACE,
                    camera_id=camera_id,
                    session_id=session_id,
                    event_time=event_time,
                    created_at=datetime.now(timezone.utc),
                    confidence=min(1.0, max(0.0, best_score)),
                    score=best_score,
                    embedding_model=self._backend.model_name,
                    model_version=self._backend.model_version,
                    quality=quality.metrics,
                    bbox=[round(value, 1) for value in candidate.bbox],
                    metadata={"source": "v2_face_recognition", "identity_claim": False},
                )
                await self._events.publish(event)
                self._mark_emitted(cooldown_key)
                emitted.append(event)
        return tuple(emitted)

    async def _detect(self, frame: np.ndarray) -> list[FaceCandidate]:
        async with self._inference_lock:
            return await self._inference_call(self._backend.detect, frame)

    async def _embed(self, frame: np.ndarray, candidate: FaceCandidate) -> np.ndarray:
        async with self._inference_lock:
            return await self._inference_call(self._backend.embed, frame, candidate)

    async def _load_profiles(self, camera_id: UUID) -> tuple[FaceProfile, ...]:
        now = time.monotonic()
        cached = self._profiles.get(camera_id)
        if cached is not None and now < cached[0]:
            return cached[1]
        async with self._profile_lock:
            cached = self._profiles.get(camera_id)
            if cached is None or time.monotonic() >= cached[0]:
                profiles = tuple(await self._repository.list_embeddings(
                    self._backend.model_name,
                    self._backend.model_version,
                    camera_id,
                ))
                cached = (time.monotonic() + self._profile_cache_seconds, profiles)
                self._profiles[camera_id] = cached
        return cached[1]

    async def _invalidate_profiles(self) -> None:
        async with self._profile_lock:
            self._profiles.clear()

    def _cooling_down(self, key: str) -> bool:
        now = time.monotonic()
        previous = self._last_event_by_key.get(key)
        return previous is not None and now - previous < self._cooldown

    def _mark_emitted(self, key: str) -> None:
        now = time.monotonic()
        self._last_event_by_key[key] = now
        if len(self._last_event_by_key) > 2048:
            self._last_event_by_key = {
                existing: timestamp
                for existing, timestamp in self._last_event_by_key.items()
                if now - timestamp < self._cooldown
            }

    def status(self) -> dict:
        return {
            "model": self._backend.model_name,
            "model_version": self._backend.model_version,
            "ready": bool(getattr(self._backend, "ready", False)),
            "match_threshold": self._match_threshold,
            "quality_gate_enabled": True,
        }


def _normalize_embedding(value: np.ndarray) -> np.ndarray:
    embedding = np.asarray(value, dtype=np.float32).reshape(-1)
    if embedding.size != EMBEDDING_DIMENSION or not np.isfinite(embedding).all():
        raise FaceRecognitionError("Face embedding has an invalid dimension or non-finite value.")
    norm = float(np.linalg.norm(embedding))
    if norm <= 1e-12:
        raise FaceRecognitionError("Face embedding has zero magnitude.")
    return embedding / norm


def _best_match(
    embedding: np.ndarray,
    profiles: tuple[FaceProfile, ...],
    model_name: str,
    model_version: str,
) -> tuple[FaceProfile | None, float]:
    best_profile: FaceProfile | None = None
    best_score = -1.0
    for profile in profiles:
        if profile.embedding_model != model_name or profile.model_version != model_version:
            continue
        stored = np.frombuffer(profile.embedding, dtype="<f4")
        if stored.size != EMBEDDING_DIMENSION or not np.isfinite(stored).all():
            log.error("Skipping malformed stored embedding for face_id=%s", profile.face_id)
            continue
        stored_norm = float(np.linalg.norm(stored))
        if stored_norm <= 1e-12:
            log.error("Skipping zero-length stored embedding for face_id=%s", profile.face_id)
            continue
        score = float(np.dot(embedding, stored / stored_norm))
        if score > best_score:
            best_profile, best_score = profile, score
    return best_profile, best_score


def _unknown_cooldown_key(camera_id: UUID, session_id: UUID, candidate, width: int, height: int) -> str:
    x1, y1, x2, y2 = candidate.bbox
    center_x = min(9, max(0, int(((x1 + x2) / 2 / max(1, width)) * 10)))
    center_y = min(9, max(0, int(((y1 + y2) / 2 / max(1, height)) * 10)))
    return f"unknown:{camera_id}:{session_id}:{center_x}:{center_y}"
