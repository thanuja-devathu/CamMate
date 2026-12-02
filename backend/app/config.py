from functools import lru_cache
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, AliasGenerator, Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACTIVATION_TIME = datetime(2000, 1, 1, tzinfo=timezone.utc)
ENV_FILE = Path(os.environ.get("CAMMATE_ENV_FILE", ROOT / ".env"))


class ConfigError(RuntimeError):
    """The configuration (.env or environment) is invalid or unusable; the message says how to fix it."""


def _setting_names(field_name: str) -> AliasChoices | str:
    """Environment names for a setting. Optional-feature settings are CAMMATE_<NAME>; the older V2_<NAME> still works."""
    if not field_name.startswith("v2_"):
        return field_name
    name = field_name[3:]
    if name.startswith("face_"):  # distinct from FACE_*, which configures reference-photo matching
        name = "enrolled_" + name
    return AliasChoices("cammate_" + name, field_name)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, extra="ignore", populate_by_name=True,
        alias_generator=AliasGenerator(validation_alias=_setting_names),
    )

    # development = backend auto-reload + Vite dev server; production = built UI served by the backend.
    app_env: Literal["development", "production"] = "production"

    # Logging: one console stream plus a size-rotated file (see app/logging_setup.py).
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_dir: Path = ROOT / "logs"
    log_max_mb: int = Field(10, ge=1)
    log_backup_count: int = Field(5, ge=1)

    # Database: PostgreSQL only. CamMate creates and owns one dedicated database (cammate_<random>) on the server this
    # administration URL points to, and never modifies any other database. The URL's own database is only used to connect.
    postgres_admin_dsn: SecretStr | None = Field(
        None,
        validation_alias=AliasChoices("CAMMATE_POSTGRES_ADMIN_DSN", "V2_POSTGRES_DSN", "postgres_admin_dsn", "v2_postgres_dsn"),
    )

    v2_tracking_enabled: bool = False
    v2_video_end_behavior: Literal["stop", "loop"] = "stop"
    v2_video_playback_rate: float = Field(1.0, gt=0, le=1, allow_inf_nan=False)
    v2_tracking_zone_config: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("CAMMATE_ZONE_CONFIG", "v2_tracking_zone_config"),
    )
    v2_tracking_camera_id: str | None = Field(
        default=None,
        min_length=1,
        validation_alias=AliasChoices("CAMMATE_CAMERA_ID", "v2_tracking_camera_id"),
    )
    v2_tracking_low_confidence: float = Field(0.10, gt=0, le=1, allow_inf_nan=False)
    v2_activation_time: datetime = Field(
        default=DEFAULT_ACTIVATION_TIME,
        validation_alias=AliasChoices("CAMMATE_ACTIVATION_TIME", "CAMMATE_V2_ACTIVATION_TIME", "v2_activation_time"),
    )
    v2_postgres_min_pool_size: int = Field(1, ge=1)
    v2_postgres_max_pool_size: int = Field(8, ge=1)
    v2_postgres_connect_timeout: float = Field(5.0, gt=0, allow_inf_nan=False)
    v2_auth_enabled: bool = Field(False, validation_alias=AliasChoices("CAMMATE_AUTH_ENABLED", "V2_AUTH_ENABLED"))
    v2_jwt_secret: SecretStr | None = Field(None, validation_alias=AliasChoices("CAMMATE_JWT_SECRET", "V2_JWT_SECRET"))
    v2_jwt_issuer: str = Field("", validation_alias=AliasChoices("CAMMATE_JWT_ISSUER", "V2_JWT_ISSUER"))
    v2_jwt_audience: str = Field("", validation_alias=AliasChoices("CAMMATE_JWT_AUDIENCE", "V2_JWT_AUDIENCE"))
    cammate_login_username: str = Field("admin", min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")
    cammate_login_password_hash: SecretStr | None = None
    event_retention_days: int = Field(7, ge=1)
    snapshot_retention_days: int = Field(7, ge=1)
    track_retention_days: int = Field(30, ge=1)
    face_retention_days: int = Field(30, ge=1)
    summary_retention_days: int = Field(365, ge=1)
    v2_retention_enabled: bool = False
    v2_retention_interval_hours: int = Field(24, ge=1)
    v2_summary_enabled: bool = False
    v2_summary_manual_enabled: bool = False
    v2_summary_check_interval_minutes: int = Field(15, ge=1)
    v2_summary_hourly_enabled: bool = True
    v2_summary_daily_enabled: bool = True
    v2_summary_weekly_enabled: bool = True
    v2_scene_summary_interval_minutes: int = Field(60, ge=0)

    # Ollama: the operator selects the monitoring model; chat uses its own fast/detailed profiles.
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3-vl:8b"
    qwen3_text_model: str = "qwen3:8b"
    ollama_timeout: float = Field(180.0, gt=0, allow_inf_nan=False)

    host: str = "0.0.0.0"
    port: int = Field(8765, ge=1, le=65535)
    cammate_demo_bind_host: str = "127.0.0.1"
    cammate_demo_runtime_dir: Path | None = None
    cammate_demo_log_path: Path | None = None
    cammate_demo_frontend_port: int | None = Field(None, ge=1, le=65535)
    frontend_host: str = "0.0.0.0"  # development mode only
    frontend_port: int = Field(5173, ge=1, le=65535)

    # Monitoring behaviour
    monitor_sample_fps: float = Field(1.0, gt=0, le=10, allow_inf_nan=False)
    monitor_analysis_workers: int = Field(5, ge=1, le=5)
    frame_context_interval_minutes: int = Field(5, ge=1, le=60)
    frame_analysis_retention_hours: int = Field(24, ge=1)
    instant_hold_seconds: float = Field(2.0, ge=0, allow_inf_nan=False)
    rule_confirmations: int = Field(2, ge=1)
    default_cooldown: int = Field(120, ge=0)

    # YOLO object detector (count estimates + boxes). Weights are downloaded once into data/models.
    yolo_enabled: bool = True
    yolo_model: str = "yolo11n.pt"  # n=fastest ... s/m/l/x = more accurate, slower
    yolo_conf: float = Field(0.35, gt=0, le=1)
    yolo_fps: float = Field(24.0, gt=0, allow_inf_nan=False)
    yolo_threads: int = 1  # CPU threads torch may use (keeps the host responsive)
    yolo_device: str = "cpu"  # "" = auto (GPU if usable, else CPU); or "cpu" / "cuda:0"
    yolo_imgsz: int = Field(480, ge=32, le=4096, multiple_of=32)

    # Zoomed person crops: a second vision pass for person-detail rules ("anyone holding a gun", "someone with a helmet")
    # whose small details the downscaled full frame misses. Costs one extra model call per check when people are visible.
    person_crop_enabled: bool = True
    person_crop_max: int = Field(6, ge=1, le=16)  # largest-confidence people checked per frame
    person_crop_side: int = Field(448, ge=64)  # crops are resized (enlarged) so their long side is this many pixels
    person_crop_min_size: int = Field(24, ge=1)  # skip person boxes smaller than this (pixels, short side)
    # Object-search rules ("a weapon is detected", "fire") re-check 4 enlarged overlapping tiles of the whole frame.
    object_tiles_enabled: bool = True

    # Face matching for reference-photo rules (OpenCV YuNet detector + SFace embeddings, CPU, models cached in data/models/face).
    # Scores are cosine similarities between face embeddings (-1..1); they are NOT probabilities or percentages.
    face_enabled: bool = True
    face_match_threshold: float = Field(0.60, ge=-1, le=1)
    face_possible_threshold: float = Field(0.363, ge=-1, le=1)
    face_detect_conf: float = Field(0.8, gt=0, le=1)
    face_min_size: int = Field(48, ge=1)
    face_fps: float = Field(2.0, gt=0, allow_inf_nan=False)
    face_confirmations: int = Field(2, ge=1)
    face_restore_enabled: bool = True
    v2_face_enabled: bool = False
    v2_face_model_license_ack: bool = False
    v2_face_model_root: Path = ROOT / "data" / "models" / "insightface"
    v2_face_backend: Literal["buffalo_l", "opencv_yunet_sface"] = "buffalo_l"
    v2_face_detector_path: Path = ROOT / "models" / "face" / "yunet" / "face_detection_yunet_2023mar.onnx"
    v2_face_embedder_path: Path = ROOT / "models" / "face" / "sface" / "face_recognition_sface_2021dec.onnx"
    v2_face_quality_threshold: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    v2_face_match_threshold: float = Field(0.60, ge=0, le=1, allow_inf_nan=False)
    v2_face_detection_threshold: float = Field(0.8, ge=0, le=1, allow_inf_nan=False)
    v2_face_min_size: int = Field(80, ge=32)
    v2_face_min_sharpness: float = Field(35.0, gt=0, allow_inf_nan=False)
    v2_face_min_brightness: float = Field(35.0, ge=0, le=255, allow_inf_nan=False)
    v2_face_max_brightness: float = Field(220.0, ge=0, le=255, allow_inf_nan=False)
    v2_face_max_clipped_fraction: float = Field(0.2, ge=0, le=1, allow_inf_nan=False)
    v2_face_max_yaw_ratio: float = Field(0.2, gt=0, le=1, allow_inf_nan=False)
    v2_face_max_roll_degrees: float = Field(20.0, gt=0, le=90, allow_inf_nan=False)
    v2_face_fps: float = Field(1.0, gt=0, le=10, allow_inf_nan=False)
    v2_face_event_cooldown_seconds: float = Field(60.0, ge=0, allow_inf_nan=False)
    v2_weapon_enabled: bool = False
    v2_weapon_detector_factory: str = ""
    v2_weapon_fps: float = Field(1.0, gt=0, le=10, allow_inf_nan=False)
    v2_weapon_confidence: float = Field(0.5, gt=0, le=1, allow_inf_nan=False)
    v2_weapon_event_cooldown_seconds: float = Field(30.0, ge=0, allow_inf_nan=False)
    v2_weapon_alerts_enabled: bool = False
    v2_weapon_mode: Literal["detector", "vlm_semantic"] = "detector"
    v2_weapon_vlm_model: str = "qwen3-vl:8b"
    v2_weapon_vlm_context: int = Field(4096, ge=2048, le=32768)
    v2_weapon_vlm_max_tokens: int = Field(384, ge=64, le=2048)
    v2_weapon_vlm_threads: int = Field(4, ge=1, le=64)
    v2_weapon_vlm_confirmation_window_seconds: float = Field(10.0, gt=0, allow_inf_nan=False)
    v2_weapon_vlm_confirmations: int = Field(2, ge=2, le=20)
    v2_weapon_vlm_snapshot_limit: int = Field(500, ge=1, le=100000)

    frame_max_side: int = Field(768, ge=64)
    chat_frame_max_side: int = Field(1280, ge=64)
    jpeg_quality: int = Field(80, ge=1, le=100)
    max_upload_mb: int = Field(2048, ge=1)

    # Telegram alerts (optional). Create a bot with @BotFather and paste its token here.
    telegram_bot_token: str = ""
    telegram_api_base: str = "https://api.telegram.org"

    # ntfy push notifications. By default start.sh starts a LOCAL ntfy server (no sudo, runs as your user)
    # so alerts and snapshots never leave your network. Each person gets their own random private topic.
    ntfy_enabled: bool = True
    ntfy_local: bool = True  # start.sh downloads/starts the official ntfy binary into ./tools
    ntfy_port: int = Field(2586, ge=1, le=65535)
    ntfy_server: str = ""  # where the BACKEND publishes; empty = local server (or https://ntfy.sh if ntfy_local=false)
    ntfy_public_url: str = ""  # what PHONES subscribe to; empty = auto-detected LAN address of this machine
    ntfy_token: str = ""  # only if your own ntfy server requires authentication
    ntfy_ios_relay: bool = False  # local server only: relay wake-ups via ntfy.sh so iOS gets instant delivery

    data_dir: Path = ROOT / "data"

    @field_validator("postgres_admin_dsn")
    @classmethod
    def validate_postgres_admin_dsn(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw_value = value.get_secret_value()
        if not raw_value:
            return None
        parsed = urlsplit(raw_value)
        if parsed.scheme not in {"postgres", "postgresql"} or not parsed.path.strip("/"):
            raise ValueError("CAMMATE_POSTGRES_ADMIN_DSN must be a PostgreSQL URL containing a database name")
        return value

    @field_validator("v2_activation_time")
    @classmethod
    def normalize_v2_activation_time(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("CAMMATE_ACTIVATION_TIME must include a timezone")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_face_thresholds(self) -> "Settings":
        if self.face_possible_threshold >= self.face_match_threshold:
            raise ValueError("FACE_POSSIBLE_THRESHOLD must be less than FACE_MATCH_THRESHOLD")
        if self.v2_postgres_min_pool_size > self.v2_postgres_max_pool_size:
            raise ValueError("CAMMATE_POSTGRES_MIN_POOL_SIZE must not exceed CAMMATE_POSTGRES_MAX_POOL_SIZE")
        if self.v2_summary_manual_enabled and not self.v2_auth_enabled:
            raise ValueError("CAMMATE_SUMMARY_MANUAL_ENABLED requires authentication")
        if self.v2_summary_enabled and not (
            self.v2_summary_hourly_enabled
            or self.v2_summary_daily_enabled
            or self.v2_summary_weekly_enabled
            or self.v2_scene_summary_interval_minutes > 0
        ):
            raise ValueError("At least one summary period or scene-summary interval must be enabled")
        if self.v2_tracking_enabled and not self.v2_tracking_zone_config:
            raise ValueError("CAMMATE_ZONE_CONFIG is required when CAMMATE_TRACKING_ENABLED=true")
        if self.v2_tracking_enabled and not self.yolo_enabled:
            raise ValueError("YOLO_ENABLED must be true when CAMMATE_TRACKING_ENABLED=true")
        if self.v2_face_enabled:
            if not self.v2_tracking_enabled:
                raise ValueError("CAMMATE_ENROLLED_FACE_ENABLED requires CAMMATE_TRACKING_ENABLED")
            if not self.v2_auth_enabled:
                raise ValueError("CAMMATE_ENROLLED_FACE_ENABLED requires CAMMATE_AUTH_ENABLED")
            if not self.v2_face_model_license_ack:
                raise ValueError("CAMMATE_ENROLLED_FACE_MODEL_LICENSE_ACK must be true after model-rights approval")
            if self.v2_face_backend == "opencv_yunet_sface" and "v2_face_match_threshold" not in self.model_fields_set:
                raise ValueError("CAMMATE_ENROLLED_FACE_MATCH_THRESHOLD must be explicitly configured for SFace")
        if self.v2_weapon_enabled and not (self.v2_tracking_enabled and self.v2_auth_enabled):
            raise ValueError("CAMMATE_WEAPON_ENABLED requires tracking and authentication")
        if self.v2_weapon_alerts_enabled and not self.v2_weapon_enabled:
            raise ValueError("CAMMATE_WEAPON_ALERTS_ENABLED requires CAMMATE_WEAPON_ENABLED")
        if self.v2_weapon_alerts_enabled and self.v2_weapon_mode == "detector":
            raise ValueError("Dedicated detector alerts require temporal confirmation, which is not implemented")
        if self.v2_face_min_brightness >= self.v2_face_max_brightness:
            raise ValueError("Enrolled-face minimum brightness must be below maximum brightness")
        if self.v2_auth_enabled:
            if self.v2_jwt_secret is None or len(self.v2_jwt_secret.get_secret_value().encode("utf-8")) < 32:
                raise ValueError("CAMMATE_JWT_SECRET must contain at least 32 characters when CAMMATE_AUTH_ENABLED=true")
            if not self.v2_jwt_issuer or not self.v2_jwt_audience:
                raise ValueError("CAMMATE_JWT_ISSUER and CAMMATE_JWT_AUDIENCE are required when CAMMATE_AUTH_ENABLED=true")
        return self

    @property
    def demo_frontend_port(self) -> int:
        if "frontend_port" in self.model_fields_set:
            return self.frontend_port
        return self.cammate_demo_frontend_port or self.port

    @property
    def ntfy_server_url(self) -> str:
        if self.ntfy_server:
            return self.ntfy_server.rstrip("/")
        return f"http://127.0.0.1:{self.ntfy_port}" if self.ntfy_local else "https://ntfy.sh"

    @property
    def ntfy_phone_url(self) -> str:
        return (self.ntfy_public_url or self.ntfy_server_url).rstrip("/")

    @property
    def telegram_configured(self) -> bool:
        return bool(self.telegram_bot_token)


@lru_cache
def get_settings() -> Settings:
    try:
        settings = Settings()
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']).upper() or 'settings'}: {issue['msg']}"
            for issue in error.errors()
        )
        raise ConfigError(f"Invalid configuration in {ENV_FILE} (or environment): {problems}") from None
    for folder in ("uploads", "snapshots", "refs"):
        try:
            (settings.data_dir / folder).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ConfigError(
                f"Cannot create {settings.data_dir / folder} ({error.strerror}). "
                "Set DATA_DIR in .env to a folder this user can write to."
            ) from error
    return settings
