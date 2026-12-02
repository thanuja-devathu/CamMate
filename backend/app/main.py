import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from contextlib import suppress
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import psycopg
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api.events import create_events_router
from api.faces import create_faces_router
from api.health import create_health_router
from api.history import create_history_router
from api.historical_chat import create_historical_chat_router
from api.login import create_login_router
from . import db
from .chat_analysis import answer_frame
from .chat_frames import ChatContextError, EvidenceCache, FrameSelectionError, build_evidence, requests_new_frames
from .config import ROOT, get_settings
from core.auth import JWTAuthenticator, Principal, UserRole, has_role
from core import storage
from core.database import PostgresDatabase, PostgresError
from core.monitoring_lease import MonitoringLeaseError
from repositories.postgres_events import PostgresEventRepository
from repositories.postgres_alerts import PostgresAlertRepository
from repositories.postgres_tracking import (
    PostgresOccupancyRepository,
    PostgresTrackRepository,
    PostgresZoneRepository,
)
from repositories.postgres_tracking_frames import PostgresTrackingFrameRepository
from repositories.postgres_cameras import PostgresCameraSessionRepository
from repositories.postgres_analysis_status import PostgresAnalysisStatusRepository
from repositories.postgres_summaries import PostgresSummaryRepository
from repositories.postgres_faces import PostgresFaceRepository
from repositories.postgres_retention import PostgresRetentionRepository, PostgresSnapshotReferenceRepository, RetentionRepositoryError
from services.events.service import EventService
from services.history.chat import HistoricalChatService, OllamaHistoricalAnswerGenerator
from services.history.retention import RetentionService
from services.history.snapshot_cleanup import SnapshotCleanupService, SnapshotCleanupError
from services.history.frame_context import FrameContextRunner
from services.history.summary import (
    DeterministicSummaryTextGenerator,
    SummaryScheduler,
    SummaryService,
)
from services.faces.insightface_backend import InsightFaceScrfdBackend
from services.faces.opencv_backend import OpenCVYuNetSFaceBackend
from services.weapons.semantic import SemanticWeaponDetector, SemanticWeaponService
from services.faces.quality import FaceQualityGate, FaceQualityPolicy
from services.faces.runtime import LiveFaceRunner
from services.faces.service import FaceRecognitionService
from services.tracking.service import TrackingService
from services.tracking.config import load_camera_tracking_configs, select_camera_tracking_config
from services.tracking.runtime import LiveTrackingRunner
from services.weapons.runtime import LiveWeaponRunner
from services.weapons.service import WeaponService, load_detector
from .rule_plan import KIND_TEXT, classify_rule
from .detector import Detector
from .faces import FaceEngine
from .fastrules import (face_rule_limitation, looks_like_count, parse_count_rule, parse_visual_count_rule,
                       presence_label, single_frame_limitation)
from .logging_setup import setup_logging
from .postgres_monitoring import PostgresMonitoringStore
from .monitor import Hub, Monitor
from .ntfy import Ntfy, NtfyError
from .ollama_client import OllamaClient, OllamaError
from .sample import SAMPLE_LABEL, build_sample
from .telegram import Telegram, TelegramError
from .video import VideoSource, encode_jpeg, validate_stream_url

settings = get_settings()
log = setup_logging(settings)
source = VideoSource(
    end_behavior=settings.v2_video_end_behavior,
    playback_rate=settings.v2_video_playback_rate,
)
monitor_ollama = OllamaClient()
ollama = (monitor_ollama if monitor_ollama.model == "qwen3-vl:32b"
          else OllamaClient(model="qwen3-vl:32b"))
slow_chat_ollama = ollama
fast_chat_ollama = (monitor_ollama if monitor_ollama.model == "qwen3-vl:8b"
                    else OllamaClient(model="qwen3-vl:8b"))
history_chat_ollama = OllamaClient(
    model=settings.qwen3_text_model,
    require_vision=False,
    generation_options={"num_ctx": 4096, "num_predict": 384, "num_thread": 4},
)
frame_context_ollama = history_chat_ollama
hub = Hub()
llm_lock = asyncio.Semaphore(5)
source_lock = asyncio.Lock()
chat_evidence = EvidenceCache()
detector = Detector(source)
faces = FaceEngine()
telegram = Telegram()
ntfy = Ntfy()
monitor = Monitor(source, monitor_ollama, llm_lock, hub, detector, telegram, ntfy, faces)
frame_context_runner = FrameContextRunner(
    source, frame_context_ollama, settings.frame_context_interval_minutes * 60,
    settings.frame_analysis_retention_hours * 3600,
)


database = PostgresDatabase(settings)
monitoring_store = PostgresMonitoringStore(database)
authenticator = JWTAuthenticator(settings) if settings.v2_auth_enabled else None
event_repository = PostgresEventRepository(database)
event_service = EventService(event_repository, hub) if event_repository else None
track_repository = PostgresTrackRepository(database)
occupancy_repository = PostgresOccupancyRepository(database)
tracking_frame_repository = PostgresTrackingFrameRepository(database)
summary_repository = PostgresSummaryRepository(database)
zone_repository = PostgresZoneRepository(database)
alert_repository = PostgresAlertRepository(database)
camera_session_repository = PostgresCameraSessionRepository(database)
analysis_repository = PostgresAnalysisStatusRepository(database)
tracking_service = None
tracking_runner = None
tracking_camera = None
face_repository = None
face_service = None
face_runner = None
weapon_runner = None
summary_camera_id = None
summary_service = None
summary_scheduler = None
snapshot_cleanup = (
    SnapshotCleanupService(settings.data_dir / "snapshots" / "weapon",
                           PostgresSnapshotReferenceRepository(database))
    if settings.v2_weapon_enabled and settings.v2_weapon_mode == "vlm_semantic" else None
)
retention_service = RetentionService(
    PostgresRetentionRepository(database),
    settings.v2_activation_time,
    settings.event_retention_days,
    settings.snapshot_retention_days,
    settings.track_retention_days,
    settings.summary_retention_days,
    settings.face_retention_days,
    snapshot_cleanup=snapshot_cleanup,
)
if settings.v2_tracking_enabled:
    if settings.v2_tracking_zone_config is None:
        raise RuntimeError("Tracking configuration passed validation without required settings.")
    tracking_configs = load_camera_tracking_configs(settings.v2_tracking_zone_config)
    tracking_camera = select_camera_tracking_config(
        tracking_configs,
        settings.v2_tracking_camera_id,
        require_uuid_key=True,
    )
    summary_camera_id = tracking_camera.camera_id
    tracking_service = TrackingService(
        track_repository,
        occupancy_repository,
        camera_session_repository,
        event_service,
        settings.v2_activation_time,
        frame_repository=tracking_frame_repository,
    )
    tracking_runner = LiveTrackingRunner(
        source,
        detector,
        tracking_service,
        tracking_camera,
        analysis_repository=analysis_repository,
        person_model=settings.yolo_model,
        camera_registry=zone_repository,
    )
    log.info("Tracking config loaded for camera '%s' (%d configured camera(s))",
             tracking_camera.key, len(tracking_configs))
if settings.v2_face_enabled:
    if tracking_runner is None or tracking_camera is None:
        raise RuntimeError("Face configuration passed validation without the required tracking services.")
    face_repository = PostgresFaceRepository(database)
    face_service = FaceRecognitionService(
        (
            OpenCVYuNetSFaceBackend(
                settings.v2_face_detector_path,
                settings.v2_face_embedder_path,
                settings.v2_face_model_license_ack,
            )
            if settings.v2_face_backend == "opencv_yunet_sface"
            else InsightFaceScrfdBackend(
                settings.v2_face_model_root,
                settings.v2_face_model_license_ack,
            )
        ),
        FaceQualityGate(FaceQualityPolicy(
            min_face_size=settings.v2_face_min_size,
            min_detection_score=(settings.v2_face_quality_threshold
                                 if settings.v2_face_quality_threshold is not None
                                 else settings.v2_face_detection_threshold),
            min_sharpness=settings.v2_face_min_sharpness,
            min_brightness=settings.v2_face_min_brightness,
            max_brightness=settings.v2_face_max_brightness,
            max_clipped_fraction=settings.v2_face_max_clipped_fraction,
            max_yaw_ratio=settings.v2_face_max_yaw_ratio,
            max_roll_degrees=settings.v2_face_max_roll_degrees,
        )),
        face_repository,
        event_service,
        settings.v2_activation_time,
        settings.v2_face_match_threshold,
        settings.v2_face_event_cooldown_seconds,
        inference_call=monitor._face_call,
    )
    face_runner = LiveFaceRunner(
        source,
        detector,
        tracking_runner,
        face_service,
        tracking_camera.camera_id,
        settings.v2_face_fps,
        analysis_repository=analysis_repository,
    )
    if isinstance(face_service.backend, OpenCVYuNetSFaceBackend):
        faces.use_backend(face_service.backend)
    monitor.pipeline.face_service = face_service
    monitor.pipeline.face_consumer = face_runner.process_correlated
if settings.v2_weapon_enabled and (settings.v2_weapon_detector_factory or settings.v2_weapon_mode == "vlm_semantic"):
    if (
        event_service is None
        or alert_repository is None
        or tracking_runner is None
        or tracking_camera is None
        or settings.v2_activation_time is None
    ):
        raise RuntimeError("Weapon configuration is missing required PostgreSQL tracking services.")
    if settings.v2_weapon_mode == "vlm_semantic":
        weapon_service = SemanticWeaponService(
            SemanticWeaponDetector(
                settings.ollama_url, settings.v2_weapon_vlm_model,
                settings.ollama_timeout, settings.v2_weapon_vlm_context,
                settings.v2_weapon_vlm_max_tokens, settings.v2_weapon_vlm_threads,
                settings.frame_max_side,
            ),
            alert_repository, event_service, settings.v2_activation_time,
            settings.v2_weapon_confidence, settings.v2_weapon_event_cooldown_seconds,
            settings.v2_weapon_alerts_enabled, settings.v2_weapon_vlm_confirmation_window_seconds,
            settings.v2_weapon_vlm_confirmations,
            settings.data_dir / "snapshots" / "weapon", settings.v2_weapon_vlm_snapshot_limit,
            settings.frame_max_side, request_semaphore=llm_lock,
        )
    else:
        weapon_service = WeaponService(
            load_detector(settings.v2_weapon_detector_factory),
            alert_repository,
            event_service,
            settings.v2_activation_time,
            settings.v2_weapon_confidence,
            settings.v2_weapon_event_cooldown_seconds,
            settings.v2_weapon_alerts_enabled,
        )
    weapon_runner = LiveWeaponRunner(
        source, detector, tracking_runner, weapon_service,
        tracking_camera.camera_id, settings.v2_weapon_fps,
        analysis_repository=analysis_repository,
    )
    if settings.v2_weapon_mode == "vlm_semantic":
        monitor.pipeline.weapon_consumer = weapon_runner.process_correlated

if tracking_runner is not None:
    def _capture_pipeline_metadata(snapshot) -> dict:
        tracking = tracking_runner.status()
        if (tracking.get("state") == "tracking"
                and tracking.get("source_generation") == snapshot.generation
                and tracking.get("connection_generation") == snapshot.connection_generation):
            return {"session_id": tracking["session_id"], "camera_id": tracking["camera_id"]}
        return {}
    monitor.pipeline.capture_metadata = _capture_pipeline_metadata
historical_chat_service = (
    HistoricalChatService(
        event_repository,
        occupancy_repository,
        alert_repository,
        OllamaHistoricalAnswerGenerator(history_chat_ollama),
        settings.v2_activation_time,
        summary_repository,
        face_repository,
        analysis_repository,
    )
    if (
        event_repository
        and occupancy_repository
        and alert_repository
        and history_chat_ollama
        and settings.v2_activation_time is not None
    )
    else None
)
if (
    database
    and event_repository
    and occupancy_repository
    and alert_repository
    and track_repository
    and summary_repository
    and event_service
    and history_chat_ollama
    and settings.v2_activation_time is not None
):
    summary_service = SummaryService(
        event_repository,
        occupancy_repository,
        alert_repository,
        track_repository,
        summary_repository,
        event_service,
        DeterministicSummaryTextGenerator(),
        settings.v2_activation_time,
        analysis_repository,
        analysis_repository.owner_metadata() if analysis_repository else None,
    )
    if settings.v2_summary_enabled:
        enabled_periods = tuple(
            period
            for period, enabled in (
                ("hourly", settings.v2_summary_hourly_enabled),
                ("daily", settings.v2_summary_daily_enabled),
                ("weekly", settings.v2_summary_weekly_enabled),
            )
            if enabled
        )
        summary_scheduler = SummaryScheduler(
            summary_service,
            settings.v2_activation_time,
            settings.v2_summary_check_interval_minutes,
            enabled_periods,
            settings.v2_scene_summary_interval_minutes,
            summary_camera_id,
        )

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_REFERENCE_BYTES = 15 * 1024 * 1024
ACTIONS = {"alarm", "telegram", "ntfy"}


async def _run_retention_worker() -> None:
    if retention_service is None:
        return
    while True:
        try:
            result = await retention_service.run(dry_run=False)
        except (RetentionRepositoryError, SnapshotCleanupError):
            log.exception("History retention failed; it will retry after the configured interval.")
        else:
            log.info("History retention completed: %s", result.affected_rows)
        await asyncio.sleep(settings.v2_retention_interval_hours * 3600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        await asyncio.to_thread(storage.prepare, settings, database)
        await asyncio.to_thread(storage.take_ownership, database, monitoring_store)
    except storage.STORAGE_ERRORS as error:
        log.critical("Cannot start: the CamMate database is unavailable: %s", error)
        await asyncio.to_thread(database.close)
        raise
    db.configure(monitoring_store)
    log.info("Database ready; this instance owns monitoring.")
    try:
        if camera_session_repository and tracking_camera:
            await camera_session_repository.recover_stale_sessions(tracking_camera.camera_id)
        if analysis_repository:
            recovered = await analysis_repository.recover_interrupted_summaries()
            if recovered:
                log.warning("Recovered %d interrupted summary analyses.", recovered)
        if snapshot_cleanup:
            if await asyncio.to_thread(snapshot_cleanup.recovery_pending):
                log.warning("Snapshot recovery is pending; run the guarded cleanup command with --apply --yes.")
        h = await monitor_ollama.health()
        if not h["reachable"]:
            log.warning("Ollama is NOT reachable at %s (%s)", settings.ollama_url, h["error"])
        elif not h["model_available"]:
            log.warning("Model '%s' is not installed on Ollama. Run: ollama pull %s",
                        settings.ollama_model, settings.ollama_model)
        elif not h["vision"]:
            log.warning("Model '%s' does not report vision capability", settings.ollama_model)
        detector.start()
        await telegram.start()
        task = asyncio.create_task(monitor.run())
        frame_context_task = asyncio.create_task(frame_context_runner.run())
        tracking_task = (
            asyncio.create_task(tracking_runner.run())
            if tracking_runner is not None
            else None
        )
        face_task = (
            asyncio.create_task(face_runner.run())
            if face_runner is not None and monitor.pipeline.face_consumer is None
            else None
        )
        weapon_task = (
            asyncio.create_task(weapon_runner.run())
            if weapon_runner is not None and monitor.pipeline.weapon_consumer is None
            else None
        )
        retention_task = (
            asyncio.create_task(_run_retention_worker())
            if settings.v2_retention_enabled and retention_service is not None
            else None
        )
        summary_task = (
            asyncio.create_task(summary_scheduler.run())
            if summary_scheduler is not None
            else None
        )
        try:
            yield
        finally:
            frame_context_task.cancel()
            with suppress(asyncio.CancelledError):
                await frame_context_task
            if weapon_task is not None:
                weapon_task.cancel()
                with suppress(asyncio.CancelledError):
                    await weapon_task
            if face_task is not None:
                face_task.cancel()
                with suppress(asyncio.CancelledError):
                    await face_task
            if summary_task is not None:
                summary_task.cancel()
                with suppress(asyncio.CancelledError):
                    await summary_task
            if retention_task is not None:
                retention_task.cancel()
                with suppress(asyncio.CancelledError):
                    await retention_task
            if tracking_task is not None:
                tracking_task.cancel()
                with suppress(asyncio.CancelledError):
                    await tracking_task
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await monitor.close()
            detector.stop()
            await telegram.stop()
            await ntfy.close()
            await asyncio.to_thread(source.close)
            if fast_chat_ollama is not monitor_ollama:
                await fast_chat_ollama.aclose()
            if ollama is not monitor_ollama:
                await ollama.aclose()
            await monitor_ollama.aclose()
            await frame_context_ollama.aclose()
    finally:
        db.configure(None)
        await asyncio.to_thread(database.close)


app = FastAPI(title="CamMate", lifespan=lifespan)


def require_legacy_role(minimum_role: UserRole):
    async def dependency(request: Request) -> Principal:
        if authenticator is None:
            raise HTTPException(status_code=503, detail="JWT authentication is not configured")
        scheme, separator, token = request.headers.get("authorization", "").partition(" ")
        if not separator or scheme.lower() != "bearer" or not token:
            raise HTTPException(status_code=401, detail="Bearer token required")
        principal = authenticator.authenticate(token)
        if not has_role(principal.role, minimum_role):
            raise HTTPException(status_code=403, detail="Insufficient role")
        return principal
    return dependency


require_legacy_viewer = require_legacy_role(UserRole.VIEWER)
require_legacy_admin = require_legacy_role(UserRole.ADMIN)

app.include_router(create_login_router(settings), prefix="/api")


@app.get("/api/v1/admin/snapshot-cleanup/audit", dependencies=[Depends(require_legacy_admin)])
async def snapshot_cleanup_audit():
    if not snapshot_cleanup:
        raise HTTPException(status_code=503, detail="Snapshot cleanup is not configured")
    try:
        return {"records": await asyncio.to_thread(snapshot_cleanup.read_audit)}
    except SnapshotCleanupError as error:
        raise HTTPException(status_code=503, detail="Snapshot audit is unavailable") from error


if database and authenticator and event_repository:
    app.include_router(
        create_health_router(database, authenticator.require_role(UserRole.VIEWER)),
        prefix="/api/v1",
        tags=["system"],
    )
    app.include_router(
        create_events_router(event_repository, authenticator),
        prefix="/api/v1",
        tags=["events"],
    )
if (
    track_repository
    and occupancy_repository
    and alert_repository
    and authenticator
):
    app.include_router(
        create_history_router(
            track_repository,
            occupancy_repository,
            alert_repository,
            authenticator,
            summary_repository,
            summary_service if settings.v2_summary_manual_enabled else None,
            analysis_repository,
        ),
        prefix="/api/v1",
        tags=["history"],
    )
if historical_chat_service and authenticator:
    app.include_router(
        create_historical_chat_router(historical_chat_service, authenticator),
        prefix="/api/v1",
        tags=["historical-chat"],
    )
if face_service and face_repository and authenticator:
    app.include_router(
        create_faces_router(face_service, face_repository, authenticator),
        prefix="/api/v1",
        tags=["faces"],
    )
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        f"http://localhost:{settings.frontend_port}",
        f"http://127.0.0.1:{settings.frontend_port}",
        f"http://{settings.cammate_demo_bind_host}:{settings.demo_frontend_port}",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- status ---------------------------------------------------------------
@app.get("/api/health")
async def health():
    return await monitor_ollama.health()


@app.get("/api/status")
async def status(principal: Principal = Depends(require_legacy_viewer)):
    if principal.role is not UserRole.ADMIN:
        source_status = source.status()
        return {
            "role": principal.role.value,
            "source": {
                "active": source_status["active"], "connected": source_status["connected"],
                "completed": source_status.get("completed", False),
            },
            "monitor": {"people_count": monitor.status()["people_count"]},
            "event_stats": db.event_stats(),
        }
    result = {
        "role": principal.role.value,
        "source": source.status(),
        "monitor": monitor.status(),
        "frame_context": db.get_frame_context(source.status()["generation"]),
        "detector": detector.status(),
        "faces": faces.status(),
        "telegram": telegram.status(),
        "ntfy": ntfy.status(),
        "event_stats": db.event_stats(),
    }
    if tracking_runner is not None:
        result["tracking"] = tracking_runner.status()
    if face_runner is not None:
        result["enrolled_faces"] = face_runner.status()
    result["weapon"] = (
        weapon_runner.status()
        if weapon_runner is not None
        else {
            "enabled": settings.v2_weapon_enabled,
            "state": "detector_model_pending" if not settings.v2_weapon_detector_factory else "disabled",
            "error": None,
        }
    )
    return result


def discard_upload(path: str | None) -> None:
    """Delete a replaced upload, but only ever files inside data/uploads (never the sample or anything else)."""
    if not path:
        return
    resolved = Path(path).resolve()
    if resolved.parent == (settings.data_dir / "uploads").resolve():
        resolved.unlink(missing_ok=True)


def current_upload() -> str | None:
    return source.path if source.kind == "file" else None


async def replace_source(kind: str | None, target: str = "", label: str = "") -> dict:
    async with source_lock:
        prev = current_upload()
        monitor.reset()
        if kind is None:
            await asyncio.to_thread(source.close)
        else:
            await asyncio.to_thread(source.open, kind, target, label)
        monitor.reset()  # discard checks that started while the old reader was shutting down
        discard_upload(prev)
        return source.status()


def validate_video(path: Path) -> None:
    cap = None
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise HTTPException(400, "Uploaded video cannot be opened. Check the file and codec.")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(400, "Uploaded video contains no decodable frames.")
    except cv2.error as e:
        raise HTTPException(400, "Uploaded video cannot be decoded.") from e
    finally:
        if cap is not None:
            cap.release()


# ---- video source ---------------------------------------------------------
class SourceIn(BaseModel):
    kind: str  # "stream" | "webcam"
    target: str


@app.post("/api/source", dependencies=[Depends(require_legacy_admin)])
async def set_source(body: SourceIn):
    if body.kind == "stream":
        try:
            url = validate_stream_url(body.target)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        label = url.split("@")[-1]  # never echo credentials back to the UI
        return await replace_source("stream", url, label)
    elif body.kind == "webcam":
        if not body.target.strip().isdigit():
            raise HTTPException(400, "Webcam target must be a device index such as 0")
        return await replace_source("webcam", body.target.strip(), f"Webcam #{body.target.strip()}")
    else:
        raise HTTPException(400, "kind must be 'stream' or 'webcam'")


@app.post("/api/source/upload", dependencies=[Depends(require_legacy_admin)])
async def upload_video(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(VIDEO_EXTS))}")
    dest = settings.data_dir / "uploads" / f"{uuid.uuid4().hex}{ext}"
    limit = settings.max_upload_mb * 1024 * 1024
    size = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
                out.write(chunk)
        await asyncio.to_thread(validate_video, dest)
        return await replace_source("file", str(dest), file.filename or dest.name)
    except OSError as error:
        log.error("Could not store upload %s: %s", dest, error)
        raise HTTPException(507, f"Could not store the uploaded video ({error.strerror}). Check free disk space and permissions.") from error
    finally:
        if source.path != str(dest):
            dest.unlink(missing_ok=True)


@app.post("/api/source/sample", dependencies=[Depends(require_legacy_admin)])
async def use_sample():
    try:
        path = await asyncio.to_thread(build_sample, settings.data_dir / "samples")
    except Exception as e:  # noqa: BLE001 - usually no internet on the very first use
        raise HTTPException(502, f"Could not create the sample video (it needs internet once): {e}") from e
    return await replace_source("file", str(path), SAMPLE_LABEL)


@app.delete("/api/source", dependencies=[Depends(require_legacy_admin)])
async def clear_source():
    return await replace_source(None)


@app.get("/api/stream.mjpg", dependencies=[Depends(require_legacy_admin)])
async def stream(request: Request, boxes: bool = True):
    # Async so a stalled camera cannot pin a worker thread; the loop ends when the browser goes away.
    async def gen():
        last_id = -1
        token = request.headers.get("authorization", "").partition(" ")[2]

        def authorized() -> bool:
            try:
                if authenticator is None or authenticator.authenticate(token).role is not UserRole.ADMIN:
                    log.warning("Live stream closed because authentication is unavailable or insufficient")
                    return False
            except HTTPException:
                log.info("Live stream closed because its token is invalid or expired")
                return False
            return True

        while not await request.is_disconnected():
            if not authorized():
                return
            fid, frame = source.latest()
            if frame is None or fid == last_id:
                if not source.status()["active"]:
                    return
                await asyncio.sleep(0.03)
                continue
            last_id = fid
            if boxes and detector.enabled:
                frame = detector.annotate(frame)
            jpg = await asyncio.to_thread(encode_jpeg, frame, 1280, 75)
            if not authorized():
                return
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(1 / 15)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/monitor/frame/{frame_id}", dependencies=[Depends(require_legacy_admin)])
async def monitor_frame(frame_id: int):
    frame_jpeg = monitor.processing_frame_jpeg(frame_id)
    if frame_jpeg is None:
        raise HTTPException(404, "Analysis frame is no longer available")
    return Response(content=frame_jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ---- chat -----------------------------------------------------------------
class ChatIn(BaseModel):
    message: str = Field(max_length=2000)
    history: list[dict] = []
    context_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    mode: Literal["fast", "slow"] = "fast"
    reuse_context: bool = False
    allow_previous_source: bool = False


@app.post("/api/chat", dependencies=[Depends(require_legacy_admin)])
async def chat(body: ChatIn):
    question = body.message.strip()
    if not question:
        raise HTTPException(400, "Empty message")
    if (body.reuse_context or body.allow_previous_source) and not body.context_id:
        raise HTTPException(400, "Reusing analysis frames requires a context ID.")
    try:
        recalled = False
        if body.context_id and (body.reuse_context or not requests_new_frames(question)):
            evidence = chat_evidence.recall(body.context_id, source.status()["generation"],
                                            allow_other_source=body.reuse_context or body.allow_previous_source)
            recalled = True
        else:
            snapshot = source.chat_snapshot()
            if snapshot is None:
                raise HTTPException(409, "No connected source frame is available yet")
            evidence = await asyncio.to_thread(build_evidence, snapshot, question,
                                              settings.chat_frame_max_side, settings.jpeg_quality,
                                              detector.measure, detector.labels)
            evidence = chat_evidence.remember(evidence)
    except FrameSelectionError as e:
        raise HTTPException(400, str(e)) from e
    except ChatContextError as e:
        raise HTTPException(409, str(e)) from e
    history = [] if body.context_id and not recalled else body.history
    generation = source.status()["generation"]
    frame_context = db.get_frame_context(generation)
    queue_status = db.frame_analysis_queue_status()
    context_text = None
    if frame_context is not None:
        context_text = (
            "Rolling one-hour context from completed sampled-frame analyses (not evidence of the current image):\n"
            f"{frame_context['context']}\n"
            f"Context includes {frame_context['frames_included']} analyzed frames. "
            f"Analysis queue currently has {queue_status['pending']} pending and "
            f"{queue_status['processing']} processing frames; this context may lag the live feed."
        )
    async def gen():
        yield json.dumps({"evidence": evidence, "frame_context": frame_context}) + "\n"
        try:
            model = fast_chat_ollama if body.mode == "fast" else slow_chat_ollama
            for index, frame in enumerate(evidence["frames"]):
                async with llm_lock:
                    answer = await answer_frame(model, question, frame, history, context_text)
                yield json.dumps({"delta": ("\n\n" if index else "") + answer}) + "\n"
            yield json.dumps({"done": True}) + "\n"
        except OllamaError as e:
            log.warning("Chat answer rejected or unavailable: %s", e)
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


# ---- Telegram pairing -----------------------------------------------------
@app.post("/api/telegram/pair", dependencies=[Depends(require_legacy_admin)])
def telegram_pair():
    if not telegram.configured:
        raise HTTPException(409, "Telegram is not configured on the server (TELEGRAM_BOT_TOKEN)")
    return telegram.new_pairing()


@app.get("/api/telegram/pair/{code}", dependencies=[Depends(require_legacy_admin)])
def telegram_pair_status(code: str):
    link = db.get_link(code)
    if not link:
        return {"known": False, "paired": False, "name": None}
    return {"known": True, "paired": bool(link["chat_id"]), "name": link["name"]}


@app.delete("/api/telegram/pair/{code}", dependencies=[Depends(require_legacy_admin)])
def telegram_unpair(code: str):
    db.delete_link(code)
    return {"ok": True}


# ---- ntfy setup ------------------------------------------------------------
@app.post("/api/ntfy/setup", dependencies=[Depends(require_legacy_admin)])
def ntfy_setup():
    if not ntfy.enabled:
        raise HTTPException(409, "ntfy is disabled on the server (NTFY_ENABLED=false)")
    return ntfy.new_link()


@app.get("/api/ntfy/{code}", dependencies=[Depends(require_legacy_admin)])
def ntfy_status(code: str):
    link = db.get_ntfy_link(code)
    return {"known": True, **ntfy.describe(code, link["topic"])} if link else {"known": False}


@app.post("/api/ntfy/{code}/test", dependencies=[Depends(require_legacy_admin)])
async def ntfy_test(code: str):
    link = db.get_ntfy_link(code)
    if not link:
        raise HTTPException(404, "Unknown ntfy setup, set it up again")
    try:
        await ntfy.send(link["topic"], "CamMate", "✅ Test notification: ntfy is working for you.", priority=3)
    except NtfyError as e:
        raise HTTPException(502, f"Could not reach ntfy: {e}") from e
    return {"ok": True}


@app.delete("/api/ntfy/{code}", dependencies=[Depends(require_legacy_admin)])
def ntfy_remove(code: str):
    db.delete_ntfy_link(code)
    return {"ok": True}


# ---- rules ----------------------------------------------------------------
APPROX_COUNT_NOTE = (" Counts of things the detector cannot measure are visual estimates by the model, not measured "
                     "counts, and can be off by several.")


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    if not image_bytes:
        return None
    try:
        return cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


async def read_reference_image(upload: UploadFile) -> np.ndarray:
    """Read an uploaded reference photo exactly as it will be stored (re-encoded), or raise a 4xx error."""
    raw_bytes = await upload.read(MAX_REFERENCE_BYTES + 1)
    if len(raw_bytes) > MAX_REFERENCE_BYTES:
        raise HTTPException(413, "Reference image larger than 15 MB")
    decoded = decode_image(raw_bytes)
    if decoded is None:
        raise HTTPException(400, "Reference file is not a valid image")
    stored = decode_image(encode_jpeg(decoded, 1280, 90))
    if stored is None:
        raise HTTPException(400, "Reference file is not a valid image")
    return stored


def face_reason() -> str:
    return (f"Faces are detected and compared with the reference by a dedicated face-recognition model. Similarity of "
            f"{settings.face_match_threshold:.2f} or more is a match; {settings.face_possible_threshold:.2f} or more is a "
            "possible match that you confirm or reject. Scores are similarity values, not probabilities.")


def public_rule(rule: dict) -> dict:
    """Rules are shown to everyone using the dashboard: never expose the recipient's chat id."""
    out = {field: value for field, value in rule.items() if field not in ("telegram_chat_id", "ntfy_topic")}
    if rule.get("ref_kind") == "face":
        limitation = single_frame_limitation(rule["instruction"]) or face_rule_limitation(rule["instruction"])
        out.update(mode="face", supported=not limitation, evaluation_reason=limitation or face_reason())
        return out
    plan = preview_rule(rule["instruction"], bool(rule["ref_image"]))
    out.update(plan)
    if plan["mode"] == "instant":
        cr = parse_count_rule(rule["instruction"])
        if cr is not None and (detector.counts() is None or not detector.supports(cr.labels)):
            out["mode"] = "vision"
    return out


@app.get("/api/rules", dependencies=[Depends(require_legacy_admin)])
def get_rules():
    return [public_rule(rule) for rule in db.list_rules()]


@app.get("/api/rules/preview", dependencies=[Depends(require_legacy_admin)])
def preview_rule(instruction: str = "", has_image: bool = False, reference_kind: str = ""):
    """How a rule would be evaluated: 'instant' (live detector count) or 'vision' (AI model)."""
    limitation = single_frame_limitation(instruction)
    if limitation:
        return {"mode": "vision", "supported": False, "evaluation_reason": limitation}
    if reference_kind == "face":
        limitation = face_rule_limitation(instruction)
        return {"mode": "face", "supported": not limitation, "evaluation_reason": limitation or face_reason()}
    if not has_image and looks_like_count(instruction) and parse_visual_count_rule(instruction) is None:
        return {"mode": "vision", "supported": False, "approximate_count": True,
                "evaluation_reason": "Use one unambiguous count comparison per rule. "
                                     "Compound thresholds and negated count conditions cannot be evaluated safely."}
    cr = parse_count_rule(instruction.strip()) if not has_image else None
    instant = detector.enabled and cr is not None
    approximate = False
    if instant and cr is not None:
        reason = f"Uses YOLO estimates for {cr.describe()}."
        if cr.label == "vehicle":
            reason += " Vehicles means cars, trucks, buses, motorcycles and bicycles combined."
        available = detector.counts() is not None and detector.supports(cr.labels)
        if not available:
            reason += " Detector unavailable or required labels unsupported: the vision model will evaluate this rule instead."
            approximate = looks_like_count(instruction)
    else:
        reason = ("Compares overall appearance with the reference photo using the vision model. This is approximate "
                  "and not suitable for identifying a person."
                  if has_image else
                  "Objects outside YOLO's labels, attributes and complex conditions are assessed visually by the configured model.")
        if not has_image:
            reason += " " + KIND_TEXT[classify_rule(instruction).kind]
        approximate = looks_like_count(instruction)
    if approximate:
        reason += APPROX_COUNT_NOTE
        reason += " The application compares the structured subject count against the threshold, not the model's yes/no."
    if not has_image and presence_label(instruction):
        reason += " Positive alerts require a corroborating YOLO detection on the analysed frame; otherwise uncertain."
    if not has_image and (comparison := parse_visual_count_rule(instruction)) and "presenting" in comparison.label:
        reason += (" Female/male wording means estimated visible presentation, not verified sex or gender identity. "
                   "Unclear or inconsistent counts do not trigger alerts.")
    reason += " Uncertain results do not trigger alerts. Single-frame checks cannot verify movement history or duration."
    return {"mode": "instant" if instant else "vision", "supported": True, "approximate_count": approximate,
            "rule_kind": "reference" if has_image else classify_rule(instruction).kind, "evaluation_reason": reason}


@app.post("/api/rules/reference-check", dependencies=[Depends(require_legacy_admin)])
async def reference_check(image: UploadFile = File(...)):
    """Tell the user how a reference photo will be used (face matching, appearance only, or unusable) before saving."""
    stored = await read_reference_image(image)  # classify exactly what would be stored
    result = await asyncio.to_thread(faces.classify_reference, stored)
    return {field: result[field] for field in ("kind", "faces", "message")}


@app.post("/api/rules", dependencies=[Depends(require_legacy_admin)])
async def create_rule(
    instruction: str = Form(""),
    name: str = Form(""),
    actions: str = Form("alarm"),
    cooldown: int = Form(settings.default_cooldown, ge=0),
    telegram_code: str = Form(""),
    ntfy_code: str = Form(""),
    image: UploadFile | None = File(None),
):
    return await save_rule(instruction, name, actions, cooldown, telegram_code, ntfy_code, image)


@app.put("/api/rules/{rule_id}", dependencies=[Depends(require_legacy_admin)])
async def edit_rule(
    rule_id: int,
    instruction: str = Form(""),
    name: str = Form(""),
    actions: str = Form("alarm"),
    cooldown: int = Form(settings.default_cooldown, ge=0),
    telegram_code: str = Form(""),
    ntfy_code: str = Form(""),
    image: UploadFile | None = File(None),
    remove_image: bool = Form(False),
):
    existing = db.get_rule(rule_id)
    if existing is None:
        raise HTTPException(404, "Rule not found")
    return await save_rule(instruction, name, actions, cooldown, telegram_code, ntfy_code, image,
                           existing, remove_image)


async def save_rule(instruction: str, name: str, actions: str, cooldown: int, telegram_code: str,
                    ntfy_code: str, image: UploadFile | None, existing: dict | None = None,
                    remove_image: bool = False) -> dict:
    chosen_actions = list(dict.fromkeys(action.strip() for action in actions.split(",") if action.strip()))
    if not chosen_actions or not set(chosen_actions) <= ACTIONS:
        raise HTTPException(400, f"actions must be a comma separated subset of {sorted(ACTIONS)}")
    ref_name = existing["ref_image"] if existing and not remove_image else None
    ref_kind = existing["ref_kind"] if ref_name else None
    instruction = instruction.strip()
    if image is not None and image.filename:
        reference_image = await read_reference_image(image)  # what is stored is what gets analysed
        check = await asyncio.to_thread(faces.classify_reference, reference_image)
        if check["kind"] == "invalid":
            raise HTTPException(400, check["message"])
        ref_kind = check["kind"]
        instruction = instruction or ("the same person as in the reference image" if ref_kind == "face"
                                      else "the same object as in the reference image")
    if not instruction:
        raise HTTPException(400, "Describe what to watch for")
    limitation = single_frame_limitation(instruction)
    if not limitation and ref_kind == "face":
        limitation = face_rule_limitation(instruction)
    if limitation:
        raise HTTPException(400, limitation)
    if ref_kind is not None and looks_like_count(instruction):
        raise HTTPException(400, "Reference-image rules check presence, not counts. Put count thresholds in separate text rules.")
    if ref_kind is None:
        plan = preview_rule(instruction)
        if not plan["supported"]:
            raise HTTPException(400, plan["evaluation_reason"])

    chat_id = notify_name = None
    if "telegram" in chosen_actions:
        if existing and existing["telegram_chat_id"] and not telegram_code:
            chat_id, notify_name = existing["telegram_chat_id"], existing["notify_name"]
        else:
            link = db.get_link(telegram_code) if telegram_code else None
            if not telegram.configured or not link or not link["chat_id"]:
                raise HTTPException(400, "Connect Telegram first (the Telegram alert needs a linked chat)")
            chat_id, notify_name = link["chat_id"], link["name"]
            try:  # proves a new recipient is reachable before saving
                await telegram.send(chat_id, f"👁 Watching for: {instruction}\nYou will get alerts for this rule here.")
            except TelegramError as e:
                raise HTTPException(400, f"Could not message you on Telegram: {e}") from e

    topic = None
    if "ntfy" in chosen_actions:
        if existing and existing["ntfy_topic"] and not ntfy_code:
            topic = existing["ntfy_topic"]
        else:
            nlink = db.get_ntfy_link(ntfy_code) if ntfy_code else None
            if not ntfy.enabled or not nlink:
                raise HTTPException(400, "Set up ntfy first (the ntfy alert needs your private topic)")
            topic = nlink["topic"]
            try:
                await ntfy.send(topic, "CamMate", f"👁 Watching for: {instruction}", priority=2)
            except NtfyError as e:
                raise HTTPException(400, f"Could not publish to ntfy: {e}") from e

    new_reference = None
    if image is not None and image.filename:
        ref_name = f"ref_{uuid.uuid4().hex}.jpg"
        new_reference = settings.data_dir / "refs" / ref_name
        try:
            new_reference.write_bytes(encode_jpeg(reference_image, 1280, 90))
        except OSError as error:
            log.error("Could not save reference image %s: %s", ref_name, error)
            new_reference.unlink(missing_ok=True)
            raise HTTPException(507, f"Could not save the reference image ({error.strerror}). Check free disk space and permissions.") from error
    rule_name = name.strip() or instruction[:60]
    if existing and not name.strip() and existing["name"] != existing["instruction"][:60]:
        rule_name = existing["name"]
    try:
        if existing:
            rule = db.update_rule(existing["id"], rule_name, instruction, chosen_actions, ref_name, cooldown,
                                  chat_id, notify_name, topic, ref_kind)
            if rule is None:
                raise HTTPException(404, "Rule was deleted while editing")
            monitor.invalidate_rule(existing["id"])
        else:
            rule = db.add_rule(rule_name, instruction, chosen_actions, ref_name, cooldown,
                               chat_id, notify_name, topic, ref_kind)
    except (db.DatabaseError, psycopg.Error, PostgresError, MonitoringLeaseError) as error:
        log.exception("Could not save rule")
        if new_reference:
            new_reference.unlink(missing_ok=True)
        raise HTTPException(503, "Could not save the rule. Check the server database logs and retry.") from error
    except HTTPException:
        if new_reference:
            new_reference.unlink(missing_ok=True)
        raise
    return public_rule(rule)


@app.patch("/api/rules/{rule_id}", dependencies=[Depends(require_legacy_admin)])
async def toggle_rule(rule_id: int, enabled: bool):
    if not db.get_rule(rule_id):
        raise HTTPException(404, "Rule not found")
    db.set_rule_enabled(rule_id, enabled)
    monitor.invalidate_rule(rule_id)
    return public_rule(db.get_rule(rule_id))  # type: ignore[arg-type]


@app.delete("/api/rules/{rule_id}", dependencies=[Depends(require_legacy_admin)])
async def remove_rule(rule_id: int):
    rule = db.get_rule(rule_id)
    if not rule:
        raise HTTPException(404, "Rule not found")
    db.delete_rule(rule_id)
    monitor.invalidate_rule(rule_id)
    if rule["ref_image"]:
        (settings.data_dir / "refs" / rule["ref_image"]).unlink(missing_ok=True)
    return {"ok": True}


# ---- events & manual actions ---------------------------------------------
class ReviewIn(BaseModel):
    decision: str  # "confirmed" | "rejected"


@app.post("/api/events/{event_id}/review", dependencies=[Depends(require_legacy_admin)])
async def review_event(event_id: int, body: ReviewIn):
    """A person's verdict on a 'possible face match' alert."""
    if body.decision not in ("confirmed", "rejected"):
        raise HTTPException(400, "decision must be 'confirmed' or 'rejected'")
    if not db.set_event_review(event_id, body.decision):
        raise HTTPException(404, "This alert does not need a review")
    event = db.get_event(event_id)
    await hub.broadcast({"type": "event_update", "event": event})
    return event


@app.get("/api/events")
def get_events(limit: int = 50, principal: Principal = Depends(require_legacy_viewer)):
    events = db.list_events(max(1, min(limit, 200)))
    if principal.role is UserRole.ADMIN:
        return events
    return [
        {
            "created_at": event["created_at"],
            "rule_name": "Alert",
            "message": "An alert was recorded.",
            "actions": [],
            "results": {},
        }
        for event in events
    ]


@app.delete("/api/events", dependencies=[Depends(require_legacy_admin)])
async def delete_events():
    db.clear_events()
    await hub.broadcast({"type": "events_cleared"})
    return {"ok": True}


@app.delete("/api/events/{event_id}", dependencies=[Depends(require_legacy_admin)])
async def delete_event(event_id: int):
    if not db.delete_event(event_id):
        raise HTTPException(404, "Alert not found")
    await hub.broadcast({"type": "event_deleted", "event_id": event_id})
    return {"ok": True}


class TriggerIn(BaseModel):
    message: str = Field("Manually triggered by operator", max_length=500)


@app.post("/api/trigger", dependencies=[Depends(require_legacy_admin)])
async def manual_trigger(body: TriggerIn):
    _, frame = source.latest()
    return await monitor.fire(None, "Manual trigger", body.message, ["alarm"], frame)


@app.websocket("/api/ws")
async def ws_endpoint(ws: WebSocket):
    if authenticator is None:
        await ws.close(code=1008)
        return
    authorization = ws.headers.get("authorization", "")
    protocols = ws.scope.get("subprotocols", [])
    subprotocol = None
    if authorization:
        scheme, separator, token = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or len(protocols) != 0:
            await ws.close(code=1008)
            return
    elif len(protocols) == 2 and protocols[0] == "cammate.jwt":
        subprotocol, token = protocols
    else:
        await ws.close(code=1008)
        return
    try:
        await hub.add(ws, authenticator, token, subprotocol)
    except HTTPException:
        await ws.close(code=1008)
        return
    try:
        while True:
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
            authenticator.authenticate(token)
    except HTTPException:
        await ws.close(code=1008)
    except WebSocketDisconnect:
        pass
    finally:
        hub.remove(ws)


snapshot_files = StaticFiles(directory=settings.data_dir / "snapshots")
reference_files = StaticFiles(directory=settings.data_dir / "refs")


@app.get("/api/snapshots/{path:path}", dependencies=[Depends(require_legacy_admin)])
async def snapshot_file(path: str, request: Request):
    response = await snapshot_files.get_response(path, request.scope)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/refs/{path:path}", dependencies=[Depends(require_legacy_admin)])
async def reference_file(path: str, request: Request):
    response = await reference_files.get_response(path, request.scope)
    response.headers["Cache-Control"] = "no-store"
    return response

# Production: the built React app is served by FastAPI itself (single port).
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {"message": "Frontend not built. Run ./start.sh, or use the Vite dev server on :5173."}
