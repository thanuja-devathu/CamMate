"""Independent durable component workers and capture-ordered rule joins."""
import asyncio
import hashlib
import json
import logging
import time
from typing import Awaitable, Callable, TYPE_CHECKING
from datetime import datetime, timezone

import cv2
import numpy as np
from pydantic import ValidationError

from . import db
from .faces import FaceError, crop_face
from .fastrules import (face_rule_limitation, looks_like_count, parse_count_rule,
                        parse_visual_count_rule, presence_label, single_frame_limitation)
from .model_contracts import NO_RULES_SCHEMA, RULES_SCHEMA, SceneVerdict, parse_json
from .ollama_client import OllamaError, b64
from .rule_plan import DETECTOR_COUNT, OBJECT_SEARCH, PERSON_DETAIL, TEMPORAL, VISUAL_COUNT, RulePlan, classify_rule, scene_prompt
from .video import FrameSnapshot, encode_jpeg

if TYPE_CHECKING:
    from .monitor import Monitor
    from services.faces.service import FaceRecognitionService

log = logging.getLogger("frame-pipeline")


def rule_signature(rules: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rules, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class FramePipeline:
    def __init__(self, monitor: "Monitor") -> None:
        self.monitor = monitor
        self.errors: dict[str, str] = {}
        self.active = {"yolo": 0, "face": 0, "ollama": 0}
        self.face_service: "FaceRecognitionService | None" = None
        self.face_consumer: Callable[[dict, np.ndarray, list[dict], dict], Awaitable[dict]] | None = None
        self.weapon_consumer: Callable[[dict, np.ndarray, dict, dict], Awaitable[None]] | None = None
        self.capture_metadata: Callable[[FrameSnapshot], dict] | None = None
        self._join_error_at = 0.0

    def rules(self) -> list[dict]:
        return [rule for rule in db.list_rules() if rule["enabled"]]

    def required(self, rules: list[dict]) -> set[str]:
        required = {"yolo"} if self.monitor.detector.enabled else set()
        if self.face_service or any(rule.get("ref_kind") == "face" for rule in rules):
            required.add("face")
        counts_only = bool(rules) and all(
            not rule["ref_image"] and parse_count_rule(rule["instruction"]) is not None
            and self.monitor.detector.supports(parse_count_rule(rule["instruction"]).labels) for rule in rules
        )
        if not counts_only or self.weapon_consumer:
            required.add("ollama")
        return required

    async def run(self) -> None:
        tasks = [
            asyncio.create_task(self._dispatch()),
            asyncio.create_task(self._worker("yolo")),
            asyncio.create_task(self._worker("face")),
            *(asyncio.create_task(self._worker("ollama"))
              for _ in range(self.monitor.s.monitor_analysis_workers)),
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _dispatch(self) -> None:
        while True:
            try:
                rules = self.rules()
                signature = rule_signature(rules)
                required = self.required(rules)
                pending = await asyncio.to_thread(db.frames_needing_dispatch, signature, required)
                for job_id in pending:
                    await asyncio.to_thread(db.prepare_frame_batch, job_id, rules, signature, required)
                jobs = await asyncio.to_thread(db.unfinished_frame_jobs, 1)
                if jobs:
                    job = jobs[0]
                    components = await asyncio.to_thread(db.frame_component_results, job["id"])
                    if all(value["state"] == "completed" for value in components.values()):
                        await self._join(job, components)
                self.errors.pop("join", None)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.errors["join"] = f"{type(error).__name__}: {error}"
                self.monitor.last_error = self.errors["join"]
                if time.monotonic() - self._join_error_at > 5:
                    log.exception("Frame dispatch/join failed; retained for retry")
                    self._join_error_at = time.monotonic()
                await asyncio.sleep(1)
            await asyncio.sleep(0.05)

    async def _worker(self, component: str) -> None:
        while True:
            try:
                job = await asyncio.to_thread(db.claim_frame_component, component)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.errors[component] = f"Cannot claim frame component: {type(error).__name__}: {error}"
                self.monitor.last_error = self.errors[component]
                log.exception("Cannot claim %s work; retrying", component)
                await asyncio.sleep(1)
                continue
            if job is None:
                await asyncio.sleep(0.05)
                continue
            self.active[component] += 1
            self.monitor._processing_frames[job["id"]] = {
                "frame_jpeg": job["frame_jpeg"], "captured_at": job["captured_at"],
                "position": job["position"], "stage": "Independent components; waiting for required results",
            }
            try:
                frame = cv2.imdecode(np.frombuffer(job["frame_jpeg"], np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Cannot decode frame {job['id']}")
                if component == "yolo":
                    detection = await self.monitor.detector.detect_sample(frame)
                    if detection is None:
                        raise RuntimeError(self.monitor.detector.error or "YOLO is not ready")
                    counts, people = detection
                    result = {"counts": counts, "people": people}
                    await self._apply_saved_counts(job, counts, frame)
                elif component == "face":
                    result = await self._face(job, frame)
                else:
                    result = await self._ollama(job, frame)
                result["completed_at"] = time.time()
                await asyncio.to_thread(db.finish_frame_component, job, component, result)
                self.errors.pop(component, None)
            except asyncio.CancelledError:
                await asyncio.to_thread(db.finish_frame_component, job, component, None, "Worker stopped; retry required")
                raise
            except Exception as error:
                self.errors[component] = f"{type(error).__name__}: {error}"
                self.monitor.last_error = self.errors[component]
                log.exception("%s failed for frame %s; retrying only this component", component, job["id"])
                await asyncio.to_thread(db.finish_frame_component, job, component, None, self.errors[component])
            finally:
                self.active[component] -= 1

    async def _ollama(self, job: dict, frame: np.ndarray) -> dict:
        rules = json.loads(job["rules"])
        text_rules = [rule for rule in rules if not rule["ref_image"]]
        evaluable, plans, out = [], [], {}
        for rule in text_rules:
            plan = classify_rule(rule["instruction"])
            if plan.kind == TEMPORAL:
                out[str(rule["id"])] = [None, single_frame_limitation(rule["instruction"])]
                continue
            if plan.kind == DETECTOR_COUNT:
                plan = RulePlan(VISUAL_COUNT)
            evaluable.append(rule)
            plans.append(plan)
        system, user = scene_prompt(evaluable, plans, "")
        monitoring_jpeg = job["frame_jpeg"]
        if self.monitor.s.frame_max_side and max(frame.shape[:2]) > self.monitor.s.frame_max_side:
            monitoring_jpeg = await self.monitor._vision_call(
                encode_jpeg, frame, self.monitor.s.frame_max_side, self.monitor.s.jpeg_quality)
        images = [b64(monitoring_jpeg)]
        # Detail views are from this same frame, not dependent on a YOLO completion.
        if self.monitor.s.object_tiles_enabled and any(plan.kind in {PERSON_DETAIL, OBJECT_SEARCH} for plan in plans):
            from .monitor import frame_tiles
            tiles = await self.monitor._vision_call(frame_tiles, frame, self.monitor.s.person_crop_side,
                                                     self.monitor.s.jpeg_quality)
            images.extend(b64(tile) for tile in tiles)
            user += ("\nImage 1 is the full frame. Images 2-5 are overlapping enlarged quadrants of image 1. "
                     "Use them only to inspect detail; do not count the same person or object twice.")
        async with self.monitor.llm_lock:
            raw = await self.monitor.ollama.chat([
                {"role": "system", "content": system}, {"role": "user", "content": user, "images": images},
            ], RULES_SCHEMA if evaluable else NO_RULES_SCHEMA)
        try:
            verdict = SceneVerdict.model_validate(parse_json(raw))
        except (ValueError, ValidationError) as error:
            raise OllamaError(f"Invalid frame verdict: {error}") from error
        if sorted(value.id for value in verdict.rules) != list(range(1, len(evaluable) + 1)):
            raise OllamaError("Model must return every rule ID exactly once")
        for value in verdict.rules:
            rule = evaluable[value.id - 1]
            out[str(rule["id"])] = [value.triggered, value.evidence, value.observed_count]
        for rule in rules:
            if rule["ref_image"] and rule.get("ref_kind") != "face":
                out[str(rule["id"])] = list(await self.monitor._eval_ref_rule(
                    monitoring_jpeg, rule, job["captured_at"], job["position"], correlated=True))
        scene = verdict.model_dump()
        scene.update(model_name=self.monitor.ollama.model, model_version=self.monitor.ollama.model_version)
        return {"scene": scene, "rules": out}

    async def _face(self, job: dict, frame: np.ndarray) -> dict:
        rules = [rule for rule in json.loads(job["rules"]) if rule.get("ref_kind") == "face"]
        result = {"rules": {}}
        if rules:
            if self.monitor.faces is None:
                raise FaceError("Reference face recognition is unavailable")
            # All face inference, including enrolled profiles, uses the same single executor.
            result["rules"] = await self.monitor._face_call(self._score_faces, rules, frame)
        if self.face_service:
            result["profiles"] = await self.face_service.prepare_frame(frame)
        return result

    def _score_faces(self, rules: list[dict], frame: np.ndarray) -> dict:
        engine = self.monitor.faces
        if engine is None:
            raise FaceError("Reference face recognition is unavailable")
        settings = self.monitor.s
        faces, small = engine.detect(frame)
        out = {}
        for rule in rules:
            limitation = face_rule_limitation(rule["instruction"]) or single_frame_limitation(rule["instruction"])
            if limitation:
                out[str(rule["id"])] = {"score": None, "reason": limitation}
                continue
            ref_path = settings.data_dir / "refs" / rule["ref_image"]
            reference = engine.reference_embedding(ref_path)
            scored = [(engine.similarity(reference, candidate.embedding), candidate) for candidate in faces]
            if not scored:
                out[str(rule["id"])] = {"score": None, "reason": f"No comparable face ({small} too small)"}
                continue
            original_score, candidate = max(scored, key=lambda value: value[0])
            score, enhanced = original_score, None
            reason = f"Best original face similarity {original_score:.2f}"
            if settings.face_restore_enabled and original_score < settings.face_possible_threshold:
                small_faces = [value for value in scored if value[1].box[2] <= 160]
                if small_faces:
                    _, restoration_candidate = max(small_faces, key=lambda value: value[0])
                    try:
                        embedding, restored = engine.restore_embedding(restoration_candidate)
                        restored_score = engine.similarity(reference, embedding)
                        if restored_score > score:
                            score, candidate, enhanced = restored_score, restoration_candidate, restored
                    except FaceError as error:
                        log.warning("Review-only enhancement unavailable: %s", error)
                        reason += f"; enhancement unavailable: {error}"
            ref_frame = cv2.imread(str(ref_path))
            if ref_frame is None:
                raise FaceError("Reference image is missing or unreadable")
            ref_faces, _ = engine.detect(ref_frame)
            ref_crop = crop_face(ref_frame, ref_faces[0].box) if ref_faces else ref_frame
            out[str(rule["id"])] = {
                "score": score, "original_score": original_score, "reason": reason, "box": candidate.box,
                "face_crop": b64(encode_jpeg(crop_face(frame, candidate.box), 0, 88)),
                "ref_crop": b64(encode_jpeg(ref_crop, 0, 88)),
                "enhanced_crop": b64(encode_jpeg(enhanced, 0, 88)) if enhanced is not None else None,
            }
        return out

    async def _join(self, job: dict, components: dict) -> None:
        rules = json.loads(job["rules"])
        if rule_signature(self.rules()) != job["signature"]:
            return  # Dispatcher will invalidate only the rule-dependent components.
        values = {name: value["result"] for name, value in components.items()}
        scene = values.get("ollama", {}).get("scene", {})
        counts = values.get("yolo", {}).get("counts")
        people_count = counts.get("person", 0) if counts is not None else scene.get("people_count")
        frame = cv2.imdecode(np.frombuffer(job["frame_jpeg"], np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Joined frame cannot be decoded")
        if counts is not None:
            await self._apply_saved_counts(job, counts, frame)
        verdicts = []
        for rule in rules:
            if rule.get("ref_kind") == "face":
                face = values["face"]["rules"][str(rule["id"])]
                await self._apply_rule(job, rule, None, face["reason"], frame, face)
                verdicts.append({"id": rule["id"], "triggered": face["score"] is not None
                                 and face["score"] >= self.monitor.s.face_possible_threshold,
                                 "evidence": face["reason"]})
                continue
            count_rule = parse_count_rule(rule["instruction"]) if not rule["ref_image"] else None
            if count_rule and counts is not None and self.monitor.detector.supports(count_rule.labels):
                # High-rate live count evaluation is independent of the slow sampled join.
                triggered, reason = count_rule.matches(count_rule.count(counts)), count_rule.describe()
            else:
                value = values.get("ollama", {}).get("rules", {}).get(str(rule["id"]), [None, "No visual verdict"])
                triggered, reason = value[:2]
                comparison = parse_visual_count_rule(rule["instruction"]) if not rule["ref_image"] else None
                if comparison is not None:
                    observed = value[2] if len(value) > 2 else None
                    if observed is None or triggered is None:
                        triggered, reason = None, "Requested count could not be estimated; no alert."
                    elif "presenting" in comparison.label and (people_count is None or observed > people_count):
                        triggered, reason = None, "Presentation estimate conflicts with YOLO people total; no alert."
                    else:
                        from .monitor import _count_evidence
                        triggered, reason = comparison.matches(observed), _count_evidence(comparison, observed)
                elif looks_like_count(rule["instruction"]) and not rule["ref_image"]:
                    triggered, reason = None, "Count condition cannot be reduced to one comparison; no alert."
                required_label = presence_label(rule["instruction"])
                if required_label and triggered and (
                    counts is None or not self.monitor.detector.supports((required_label,)) or counts.get(required_label, 0) < 1
                ):
                    triggered, reason = None, f"Visual claim lacks a {required_label} detection on this frame; no alert."
                await self._apply_rule(job, rule, triggered, reason, frame)
            verdicts.append({"id": rule["id"], "triggered": triggered, "evidence": reason})
        metadata = json.loads(job["metadata"] or "{}")
        face_summary: dict[str, int | dict] = {
            "reference_checks": len(values.get("face", {}).get("rules", {})),
            "possible_matches": sum(
                value["score"] is not None and value["score"] >= self.monitor.s.face_possible_threshold
                for value in values.get("face", {}).get("rules", {}).values()),
        }
        if (self.face_consumer or self.weapon_consumer) and not metadata.get("session_id"):
            log.warning("Frame %s has no captured tracking session; event publication is skipped", job["id"])
        if self.face_consumer and "profiles" in values.get("face", {}):
            face_summary["profiles"] = await self.face_consumer(job, frame, values["face"]["profiles"], metadata)
        if self.weapon_consumer and scene:
            await self.weapon_consumer(job, frame, scene, metadata)
        if rule_signature(self.rules()) != job["signature"]:
            return
        summary = scene.get("summary") or (
            ", ".join(f"{label}: {count}" for label, count in (counts or {}).items()) or "No supported objects detected")
        if counts is not None and scene:
            summary += " YOLO estimates on this frame: " + (
                ", ".join(f"{label}: {count}" for label, count in counts.items()) or "no supported objects detected") + "."
        if "face" in values:
            summary += (f" Reference-face checks: {face_summary['reference_checks']}; "
                        f"possible matches: {face_summary['possible_matches']}.")
            profiles = face_summary.get("profiles", {})
            if isinstance(profiles, dict) and profiles.get("status") == "completed":
                summary += (f" Profile faces accepted: {profiles['accepted']}; "
                            f"enrolled matches: {profiles['matches']}.")
        result = {
            "status": "completed", "frame_id": job["id"], "source_key": job["source_key"],
            "captured_at": job["captured_at"], "position": job["position"], "summary": summary,
            "people_count": people_count, "activities": scene.get("activities", []),
            "weapon": {"visible": scene.get("weapon_visible"), "type": scene.get("weapon_type", "unknown"),
                       "person_holding": scene.get("person_holding_weapon"),
                       "threatening_action": scene.get("threatening_action_visible"),
                       "confidence": scene.get("weapon_confidence"), "evidence": scene.get("weapon_evidence", ""),
                       "uncertainty": scene.get("weapon_uncertainty", "")},
            "faces": face_summary, "frame_quality": scene.get("frame_quality", "uncertain"),
            "components": {name: {"ready": True, "attempts": components[name]["attempts"],
                                  "completed_at": value["completed_at"]}
                           for name, value in values.items()},
            "detections": values.get("yolo", {}), "required": sorted(components), "rules": verdicts,
            "delay_seconds": max(0, time.time() - job["captured_at"]),
            "tracking_session_id": metadata.get("session_id"),
        }
        await asyncio.to_thread(db.complete_frame_analysis, job["id"], result)
        self.monitor.summary, self.monitor.people_count = summary, people_count
        self.monitor.last_run = time.monotonic()
        self.monitor.analyses += 1
        self.monitor.last_error = "; ".join(self.errors.values()) or None
        self.monitor._processing_frames.pop(job["id"], None)

    async def _apply_saved_counts(self, job: dict, counts: dict, frame: np.ndarray) -> None:
        if self.monitor.source.status()["connected"] and job["source_key"] == self.monitor._sample_source_key:
            return  # The high-rate live hold loop owns these count checks.
        for rule in json.loads(job["rules"]):
            comparison = parse_count_rule(rule["instruction"]) if not rule["ref_image"] else None
            if comparison is not None and self.monitor.detector.supports(comparison.labels):
                from .fastrules import plural
                count = comparison.count(counts)
                reason = f"{count} {plural(comparison.label, count)} detected ({comparison.describe()})"
                await self._apply_rule(job, rule, comparison.matches(count), reason, frame, count_mode=True)

    async def _apply_rule(self, job, rule, triggered, reason, frame, face=None, *, count_mode=False):
        signature = rule_signature([rule])
        current = db.get_rule(rule["id"])
        if current is None or not current["enabled"] or rule_signature([current]) != signature:
            return
        last_job, state = await asyncio.to_thread(
            db.load_frame_rule_state, job["source_key"], rule["id"], signature)
        if last_job >= job["id"]:
            return
        state.setdefault("last_fired", 0)
        state.setdefault("streak", 0)
        state["reason"], state["active"] = reason, False
        if count_mode:
            latest = await asyncio.to_thread(db.latest_rule_event, rule["id"], job["source_key"])
            if latest is not None:
                state["last_fired"] = max(state["last_fired"], latest["created_at"])
            if not triggered:
                state["count_since"] = None
            elif state.get("count_since") is None:
                state["count_since"] = job["captured_at"]
            held = bool(triggered and job["captured_at"] - state["count_since"] >= self.monitor.s.instant_hold_seconds)
            state["streak"], confirmations = int(held), 1
        elif face is not None:
            positive = face["score"] is not None and face["score"] >= self.monitor.s.face_possible_threshold
            state["scores"] = (state.get("scores", []) + [face["score"]])[-self.monitor.s.face_confirmations:] if positive else []
            state["original_scores"] = (
                state.get("original_scores", []) + [face["original_score"]])[-self.monitor.s.face_confirmations:] if positive else []
            state["streak"] = len(state["scores"])
            confirmations = self.monitor.s.face_confirmations
        else:
            state["streak"] = state["streak"] + 1 if triggered else 0
            confirmations = self.monitor.s.rule_confirmations
        now = time.time()
        existing = await asyncio.to_thread(db.frame_event, job["id"], rule["id"])
        if existing:
            state["last_fired"], state["active"] = existing["created_at"], True
        elif state["streak"] >= confirmations and now - state["last_fired"] >= rule["cooldown"]:
            current = db.get_rule(rule["id"])
            if current is None or not current["enabled"] or rule_signature([current]) != signature:
                return
            extra = {"frame_job_id": job["id"], "captured_at": job["captured_at"],
                     "alert_delay_seconds": max(0, now - job["captured_at"]),
                     "source_key": job["source_key"],
                     "source_frame_number": json.loads(job["metadata"] or "{}").get("source_frame_number")}
            if face is not None:
                import base64
                strong = min(state["original_scores"]) >= self.monitor.s.face_match_threshold
                level = min(state["original_scores"] if strong else state["scores"])
                extra.update(kind="face_match" if strong else "face_possible", score=round(level, 3),
                             review=None if strong else "pending")
                for name, key in (("face_crop", "face_crop"), ("ref_crop", "ref_image"), ("enhanced_crop", "enhanced_crop")):
                    if face.get(name) and (name != "enhanced_crop" or not strong):
                        filename = f"frame_{job['id']}_rule_{rule['id']}_{name}.jpg"
                        (self.monitor.s.data_dir / "snapshots" / filename).write_bytes(base64.b64decode(face[name]))
                        extra[key] = filename
                reason = (f"Face match (similarity {level:.2f})" if strong else
                          f"Possible face match (similarity {level:.2f}); confirm or reject in the dashboard.")
            captured = datetime.fromtimestamp(job["captured_at"], timezone.utc).isoformat()
            reason += f" [Captured {captured}; analysis delay {extra['alert_delay_seconds']:.1f}s]"
            await self.monitor.fire(rule["id"], rule["name"], reason, rule["actions"], frame,
                                    {"telegram": rule.get("telegram_chat_id"), "ntfy": rule.get("ntfy_topic")}, extra)
            state["last_fired"], state["active"] = now, True
        await asyncio.to_thread(db.save_frame_rule_state, job["source_key"], rule["id"], signature, job["id"], state)
        if job["source_key"] == self.monitor._sample_source_key:
            self.monitor.rule_state[rule["id"]] = state

    def status(self) -> dict:
        return {"workers": {"yolo": 1, "face": 1, "ollama": self.monitor.s.monitor_analysis_workers},
                "active": dict(self.active), "errors": dict(self.errors),
                "join": "capture_order", "rule_policy": "current_when_processed"}
