"""Opt-in local VLM weapon analysis with temporal confirmation."""

import asyncio
import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.events import EventEnvelope, EventType
from services.history.models import AlertRecord
from services.tracking.models import utc_timestamp
from services.weapons.service import (
    WeaponAnalysisTimeout, WeaponDetectionError, WeaponInvalidResponse, WeaponModelUnavailable, WeaponService,
)

PROMPT_VERSION = "semantic-weapon-v1"


class SemanticResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    analysis_executed: bool
    weapon_visible: bool
    weapon_type: Literal["handgun", "rifle", "knife", "other", "unknown"]
    person_holding_weapon: bool
    threatening_action_visible: bool
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    evidence: str = Field(max_length=240)
    uncertainty: str = Field(max_length=240)

    @model_validator(mode="after")
    def consistent(self):
        if not self.analysis_executed:
            raise ValueError("Analysis was not executed")
        if not self.weapon_visible and (self.person_holding_weapon or self.threatening_action_visible):
            raise ValueError("A weapon action requires a visible weapon")
        if self.threatening_action_visible and not self.person_holding_weapon:
            raise ValueError("A threatening action requires a person holding a weapon")
        return self

    def positive(self, threshold: float) -> bool:
        return (
            self.weapon_visible
            and self.weapon_type != "unknown"
            and self.uncertainty.strip().lower() in {"none", "no uncertainty"}
            and self.confidence >= threshold
        )


class SemanticWeaponDetector:
    def __init__(self, base_url: str, model_name: str, timeout: float, context: int,
                 max_tokens: int = 384, threads: int = 4, max_side: int = 768):
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Semantic weapon analysis requires a loopback Ollama URL.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Semantic weapon analysis URL cannot contain credentials, query or fragment.")
        self._url = base_url.rstrip("/")
        self.model_name = model_name
        self.model_version = "unresolved"
        self._timeout = timeout
        self._context = context
        self._max_tokens = max_tokens
        self._threads = threads
        self._max_side = max_side

    def analyze(self, frame: np.ndarray) -> SemanticResult:
        height, width = frame.shape[:2]
        scale = min(1.0, self._max_side / max(height, width))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
        encoded, jpeg = cv2.imencode(".jpg", frame)
        if not encoded:
            raise WeaponDetectionError("Could not encode the semantic-analysis frame.")
        schema = SemanticResult.model_json_schema()
        messages = [
            {"role": "system", "content": (
                "Inspect only the supplied frame. Do not guess hidden objects or actions. "
                "Return a JSON object matching the schema. Set uncertainty to 'none' only "
                "when the visible weapon is unambiguous. Confidence is a model score, not a probability. "
                f"Schema: {json.dumps(schema)}"
            )},
            {"role": "user", "content": "Describe visible weapons and actions.",
             "images": [base64.b64encode(jpeg).decode("ascii")]},
        ]
        try:
            with httpx.Client(base_url=self._url, timeout=self._timeout, trust_env=False) as client:
                listing = client.get("/api/tags")
                listing.raise_for_status()
                models = listing.json()["models"]
                if not isinstance(models, list):
                    raise WeaponDetectionError("Local VLM model inventory is invalid.")
                digest = next(
                    (item.get("digest") for item in models
                     if isinstance(item, dict) and item.get("name") == self.model_name
                     and isinstance(item.get("digest"), str)),
                    None,
                )
                if not digest:
                    raise WeaponModelUnavailable("Configured local VLM or its model digest is unavailable.")
                response = client.post("/api/chat", json={
                    "model": self.model_name, "messages": messages, "stream": False,
                    "think": False, "format": "json",
                    "options": {
                        "num_ctx": self._context, "num_predict": self._max_tokens,
                        "num_thread": self._threads, "temperature": 0,
                    },
                })
                response.raise_for_status()
                message = response.json()["message"]
                if not isinstance(message, dict):
                    raise WeaponDetectionError("Semantic analyzer returned an invalid message.")
                content = message.get("content") or message.get("thinking")
                if not isinstance(content, str) or not content.strip():
                    raise WeaponDetectionError("Semantic analyzer returned no JSON response.")
            result = SemanticResult.model_validate_json(content)
        except WeaponDetectionError:
            raise
        except httpx.TimeoutException as error:
            raise WeaponAnalysisTimeout("Semantic weapon analysis timed out.") from error
        except (KeyError, TypeError, ValueError, ValidationError) as error:
            raise WeaponInvalidResponse("Semantic weapon analysis returned invalid data.") from error
        except httpx.HTTPError as error:
            raise WeaponDetectionError(f"Semantic weapon analysis failed: {type(error).__name__}") from error
        self.model_version = digest
        return result


class SemanticWeaponService(WeaponService):
    def __init__(self, detector, repository, events, activation_time, threshold, cooldown_seconds,
                 create_alerts, confirmation_window_seconds, confirmations=2,
                 snapshot_dir: Path | None = None, snapshot_limit=500, snapshot_max_side=768,
                 request_semaphore: asyncio.Semaphore | None = None):
        super().__init__(detector, repository, events, activation_time, threshold, cooldown_seconds, False)
        self._create_alerts = create_alerts
        if confirmation_window_seconds <= 0:
            raise ValueError("Confirmation window must be positive.")
        if confirmations < 2:
            raise ValueError("At least two positive samples are required.")
        if snapshot_dir is None or snapshot_limit < 1 or snapshot_max_side < 1:
            raise ValueError("A protected snapshot directory and positive limit are required.")
        self._window = confirmation_window_seconds
        self._confirmations = confirmations
        self._snapshot_dir = snapshot_dir
        self._snapshot_limit = snapshot_limit
        self._snapshot_max_side = snapshot_max_side
        self._request_semaphore = request_semaphore
        self._candidates: dict[tuple[UUID, UUID], tuple[datetime, str, int, bool]] = {}
        self._confirmed_at: dict[tuple[UUID, UUID], datetime] = {}
        self._candidate_at: dict[tuple[UUID, UUID], datetime] = {}
        self._analysis_status = "not_analyzed"
        self._analysis_frame: tuple[UUID, UUID, int] | None = None

    def status(self) -> dict:
        return {
            **super().status(),
            "analysis_mode": "VLM_SEMANTIC_WEAPON_ANALYSIS",
            "analysis_status": self._analysis_status,
            "required_confirmations": self._confirmations,
            "confirmation_window_seconds": self._window,
            "snapshot_limit": self._snapshot_limit,
        }

    def use_scene_model(self, name: str, version: str) -> None:
        self._detector.model_name, self._detector.model_version = name, version

    async def end_session(self, camera_id: UUID, session_id: UUID) -> None:
        await super().end_session(camera_id, session_id)
        key = (camera_id, session_id)
        self._candidates.pop(key, None)
        self._confirmed_at.pop(key, None)
        self._candidate_at.pop(key, None)
        if self._analysis_frame is not None and self._analysis_frame[:2] == key:
            self._analysis_frame = None

    def frame_analysis_status(self, camera_id: UUID, session_id: UUID, frame_number: int) -> str | None:
        return self._analysis_status if self._analysis_frame == (camera_id, session_id, frame_number) else None

    async def _commit_pending(self, key):
        event = await super()._commit_pending(key)
        if event.metadata["verification"] == "confirmed":
            self._confirmed_at[key] = event.event_time
            self._candidates.pop(key, None)
        else:
            self._candidates[key] = (
                event.event_time, event.model_extra["weapon_class"], 1,
                event.metadata["threatening_action_visible"],
            )
            self._candidate_at[key] = event.event_time
        return event

    async def process_frame(self, camera_id, session_id, frame_number, frame, captured_at, *,
                            result: SemanticResult | None = None):
        captured_at = utc_timestamp(captured_at, "captured_at")
        if captured_at < self._activation:
            return None
        if frame_number < 1 or frame.ndim != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
            raise WeaponDetectionError("Semantic weapon analyzer received an invalid frame.")
        key = (camera_id, session_id)
        async with self._lock:
            if key in self._pending:
                await self._commit_pending(key)
            if frame_number <= self._last_frame.get(key, 0):
                return None
            confirmed_at = self._confirmed_at.get(key)
            if confirmed_at is not None and (captured_at - confirmed_at).total_seconds() < self._cooldown:
                return None
            try:
                if result is None:
                    if self._request_semaphore is None:
                        result = await asyncio.to_thread(self._detector.analyze, frame)
                    else:
                        async with self._request_semaphore:
                            result = await asyncio.to_thread(self._detector.analyze, frame)
            except WeaponDetectionError:
                self._analysis_status = "analysis_failed"
                raise
            if not isinstance(result, SemanticResult):
                self._analysis_status = "analysis_failed"
                raise WeaponDetectionError("Semantic analyzer returned an invalid result.")
            self._analysis_frame = (camera_id, session_id, frame_number)
            if result.positive(self._threshold):
                self._analysis_status = "weapon_present"
            elif (not result.weapon_visible and result.confidence >= self._threshold
                  and result.uncertainty.strip().lower() in {"none", "no uncertainty"}):
                self._analysis_status = "weapon_absent"
            else:
                self._analysis_status = "uncertain"
            if not result.positive(self._threshold):
                self._candidates.pop(key, None)
                self._last_frame[key] = frame_number
                return None
            first = self._candidates.get(key)
            elapsed = (captured_at - first[0]).total_seconds() if first else -1
            nearby = bool(first and 0 < elapsed <= self._window and first[1] == result.weapon_type)
            confirmed = bool(nearby and first and first[2] + 1 >= self._confirmations)
            if nearby and not confirmed and first:
                self._candidates[key] = (
                    first[0], first[1], first[2] + 1, first[3] and result.threatening_action_visible,
                )
                self._last_frame[key] = frame_number
                return None
            previous_candidate = self._candidate_at.get(key)
            if not confirmed and previous_candidate is not None and (
                captured_at - previous_candidate
            ).total_seconds() < self._cooldown:
                self._candidates[key] = (
                    captured_at, result.weapon_type, 1, result.threatening_action_visible,
                )
                self._last_frame[key] = frame_number
                return None
            verification = "confirmed" if confirmed else "unverified"
            threat_confirmed = bool(confirmed and first and first[3] and result.threatening_action_visible)
            event_id = uuid4()
            snapshot_path = await asyncio.to_thread(self._save_snapshot, frame, event_id)
            event = EventEnvelope(
                event_id=event_id,
                event_type=EventType.THREAT_DETECTED if threat_confirmed else EventType.WEAPON_DETECTED,
                camera_id=camera_id, session_id=session_id, event_time=captured_at,
                created_at=datetime.now(timezone.utc), confidence=result.confidence,
                snapshot_path=snapshot_path,
                weapon_class=result.weapon_type, model_name=self._detector.model_name,
                model_version=self._detector.model_version, source_frame_number=frame_number,
                description=f"VLM reported a possible {result.weapon_type}; {verification} by temporal sampling.",
                metadata={
                    "source": "VLM_SEMANTIC_WEAPON_ANALYSIS", "verification": verification,
                    "prompt_version": PROMPT_VERSION, "threshold": self._threshold,
                    "confirmation_window_seconds": self._window,
                    "required_confirmations": self._confirmations,
                    "person_holding_weapon": result.person_holding_weapon,
                    "threatening_action_visible": result.threatening_action_visible,
                    "evidence": result.evidence, "uncertainty": result.uncertainty,
                },
            )
            alert = None
            if confirmed and self._create_alerts:
                alert = AlertRecord(
                    alert_id=uuid4(), event_time=captured_at, created_at=event.created_at,
                    resolved_at=None, rule_id=None, event_id=event.event_id,
                    event_event_time=captured_at, status="open", severity="high",
                    metadata={"source": "VLM_SEMANTIC_WEAPON_ANALYSIS", "verification": verification},
                    camera_id=camera_id,
                )
            self._pending[key] = (frame_number, event, alert)
            return await self._commit_pending(key)

    def _save_snapshot(self, frame: np.ndarray, event_id: UUID) -> str:
        try:
            self._snapshot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            if sum(1 for path in self._snapshot_dir.iterdir() if path.suffix == ".jpg") >= self._snapshot_limit:
                raise WeaponDetectionError("Semantic weapon snapshot capacity is exhausted.")
            height, width = frame.shape[:2]
            scale = min(1.0, self._snapshot_max_side / max(height, width))
            if scale < 1:
                frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
            encoded, image = cv2.imencode(".jpg", frame)
            if not encoded:
                raise WeaponDetectionError("Could not encode the weapon evidence snapshot.")
            path = self._snapshot_dir / f"{event_id}.jpg"
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                with os.fdopen(descriptor, "wb") as target:
                    target.write(image.tobytes())
            except OSError:
                path.unlink(missing_ok=True)
                raise
        except WeaponDetectionError:
            raise
        except (OSError, cv2.error) as error:
            raise WeaponDetectionError(f"Unable to store weapon snapshot: {type(error).__name__}") from error
        return f"/api/snapshots/weapon/{event_id}.jpg"
