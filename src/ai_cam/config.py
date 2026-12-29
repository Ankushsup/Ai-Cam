"""Environment-driven configuration for Ai-Cam."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(raw: str | None, default: int, *, minimum: int | None = None) -> int:
    if raw is None or raw.strip() == "":
        val = default
    else:
        val = int(raw.strip())
    if minimum is not None and val < minimum:
        return minimum
    return val


def _parse_float(raw: str | None, default: float, *, minimum: float | None = None) -> float:
    if raw is None or raw.strip() == "":
        val = default
    else:
        val = float(raw.strip())
    if minimum is not None and val < minimum:
        return minimum
    return val


def _parse_csv(raw: str | None, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if raw is None or raw.strip() == "":
        return default
    parts = [item.strip() for item in raw.split(",")]
    return tuple(item for item in parts if item)


@dataclass(slots=True)
class AppConfig:
    """Validated runtime settings loaded from environment / .env."""

    # Source selection
    camera_source: str = "ezykam_cloud"

    # EzyKam+ cloud
    ezykam_base_url: str = "https://web.ezykam.com"
    ezykam_region: str = "EU"
    ezykam_camera_ids: tuple[str, ...] = ()
    ezykam_camera_name: str = ""
    ezykam_stream_profile: str = "main"
    ezykam_ice_policy: str | None = None

    # Telegram
    telegram_bot_token: str = field(default="", repr=False)
    telegram_chat_id: str = ""
    telegram_allowed_chat_ids: tuple[str, ...] = ()

    # Recording
    recording_mode: str = "24x7"  # 24x7 | schedule | event | off
    recording_schedule: str = "22:00-06:00"
    recording_segment_seconds: int = 300
    recording_fps: int = 10
    max_storage_gb: float = 40.0
    retention_days: int = 14

    # AI detection
    ai_enabled: bool = True
    ai_schedule: str = "24x7"
    ai_backend: str = "auto"  # auto | yolo | onnx | motion
    ai_model: str = "yolo11n.pt"
    ai_confidence: float = 0.45
    ai_static_confidence: float = 0.78
    ai_stationary_suppress_seconds: float = 25.0
    ai_min_person_height_ratio: float = 0.12
    ai_min_person_area_ratio: float = 0.0032
    ai_target_classes: tuple[str, ...] = ("person",)
    ai_motion_sensitivity: float = 25.0
    ai_motion_min_area_ratio: float = 0.008
    ai_heartbeat_seconds: float = 8.0
    ai_check_interval_seconds: float = 0.8
    ai_confirm_frames: int = 2
    ai_confirm_window_seconds: float = 5.0
    alert_cooldown_seconds: float = 60.0
    alert_clip_pre_seconds: int = 5
    alert_clip_post_seconds: int = 5

    # Optional Stage-2 Gemini Vision verification
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-2.5-flash"
    gemini_gate_alerts: bool = False

    # PTZ Auto-Rotate Patrol (works in Phase 1 Cloud PTZ and Phase 2 ONVIF)
    patrol_enabled: bool = True
    patrol_schedule: str = "24x7"
    patrol_dwell_seconds: float = 60.0
    patrol_step_seconds: float = 1.2
    patrol_stops: int = 3

    # Phase 2 placeholders (ONVIF / RTSP)
    rtsp_url: str = field(default="", repr=False)
    onvif_host: str = ""
    onvif_port: int = 8000
    onvif_username: str = "admin"
    onvif_password: str = field(default="", repr=False)

    # Paths & runtime
    timezone: str = "Asia/Kolkata"
    data_dir: Path = Path("./data")
    log_level: str = "INFO"

    @property
    def session_path(self) -> Path:
        return self.data_dir / "session" / "ezykam_session.json"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def alerts_dir(self) -> Path:
        return self.data_dir / "alerts"

    @property
    def checkpoints_path(self) -> Path:
        return self.data_dir / "checkpoints.json"

    @property
    def learned_zones_path(self) -> Path:
        return self.data_dir / "learned_zones.json"

    @property
    def feedback_dataset_dir(self) -> Path:
        return self.data_dir / "feedback_dataset"

    @property
    def tzinfo(self) -> ZoneInfo:
        try:
            return ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError:
            return ZoneInfo("UTC")

    @property
    def authorized_chat_ids(self) -> set[str]:
        ids = set(self.telegram_allowed_chat_ids)
        if self.telegram_chat_id:
            ids.add(self.telegram_chat_id)
        return ids

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> AppConfig:
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        rec_mode = (os.getenv("RECORDING_MODE") or "24x7").strip().lower()
        if rec_mode not in {"24x7", "schedule", "event", "off"}:
            rec_mode = "24x7"

        stream_profile = (os.getenv("EZYKAM_STREAM_PROFILE") or "main").strip().lower()
        if stream_profile not in {"main", "sub"}:
            stream_profile = "main"

        ice_policy = (os.getenv("EZYKAM_ICE_POLICY") or "").strip().lower() or None
        if ice_policy not in {None, "relay", "all"}:
            ice_policy = None

        ai_backend = (os.getenv("AI_BACKEND") or "auto").strip().lower()
        if ai_backend not in {"auto", "yolo", "onnx", "motion"}:
            ai_backend = "auto"

        return cls(
            camera_source=(os.getenv("CAMERA_SOURCE") or "ezykam_cloud").strip().lower(),
            ezykam_base_url=(os.getenv("EZYKAM_BASE_URL") or "https://web.ezykam.com").strip(),
            ezykam_region=(os.getenv("EZYKAM_REGION") or "EU").strip().upper(),
            ezykam_camera_ids=_parse_csv(os.getenv("EZYKAM_CAMERA_ID")),
            ezykam_camera_name=(os.getenv("EZYKAM_CAMERA_NAME") or "").strip(),
            ezykam_stream_profile=stream_profile,
            ezykam_ice_policy=ice_policy,
            telegram_bot_token=(os.getenv("TELEGRAM_BOT_TOKEN") or "").strip(),
            telegram_chat_id=(os.getenv("TELEGRAM_CHAT_ID") or "").strip(),
            telegram_allowed_chat_ids=_parse_csv(os.getenv("TELEGRAM_ALLOWED_CHAT_IDS")),
            recording_mode=rec_mode,
            recording_schedule=(os.getenv("RECORDING_SCHEDULE") or "22:00-06:00").strip(),
            recording_segment_seconds=_parse_int(
                os.getenv("RECORDING_SEGMENT_SECONDS"), 300, minimum=10
            ),
            recording_fps=_parse_int(os.getenv("RECORDING_FPS"), 10, minimum=1),
            max_storage_gb=_parse_float(os.getenv("MAX_STORAGE_GB"), 40.0, minimum=1.0),
            retention_days=_parse_int(os.getenv("RETENTION_DAYS"), 14, minimum=1),
            ai_enabled=_parse_bool(os.getenv("AI_ENABLED"), True),
            ai_schedule=(os.getenv("AI_SCHEDULE") or "24x7").strip(),
            ai_backend=ai_backend,
            ai_model=(os.getenv("AI_MODEL") or "yolo11n.pt").strip(),
            ai_confidence=_parse_float(os.getenv("AI_CONFIDENCE"), 0.45, minimum=0.05),
            ai_static_confidence=_parse_float(
                os.getenv("AI_STATIC_CONFIDENCE"), 0.78, minimum=0.05
            ),
            ai_stationary_suppress_seconds=_parse_float(
                os.getenv("AI_STATIONARY_SUPPRESS_SECONDS"), 25.0, minimum=0.0
            ),
            ai_min_person_height_ratio=_parse_float(
                os.getenv("AI_MIN_PERSON_HEIGHT_RATIO"), 0.12, minimum=0.0
            ),
            ai_min_person_area_ratio=_parse_float(
                os.getenv("AI_MIN_PERSON_AREA_RATIO"), 0.0032, minimum=0.0
            ),
            ai_target_classes=_parse_csv(os.getenv("AI_TARGET_CLASSES"), ("person",)),
            ai_motion_sensitivity=_parse_float(
                os.getenv("AI_MOTION_SENSITIVITY"), 25.0, minimum=1.0
            ),
            ai_motion_min_area_ratio=_parse_float(
                os.getenv("AI_MOTION_MIN_AREA_RATIO"), 0.008, minimum=0.0005
            ),
            ai_heartbeat_seconds=_parse_float(
                os.getenv("AI_HEARTBEAT_SECONDS"), 8.0, minimum=0.5
            ),
            ai_check_interval_seconds=_parse_float(
                os.getenv("AI_CHECK_INTERVAL_SECONDS"), 0.8, minimum=0.1
            ),
            ai_confirm_frames=_parse_int(os.getenv("AI_CONFIRM_FRAMES"), 2, minimum=1),
            ai_confirm_window_seconds=_parse_float(
                os.getenv("AI_CONFIRM_WINDOW_SECONDS"), 5.0, minimum=0.5
            ),
            alert_cooldown_seconds=_parse_float(
                os.getenv("ALERT_COOLDOWN_SECONDS"), 60.0, minimum=1.0
            ),
            alert_clip_pre_seconds=_parse_int(
                os.getenv("ALERT_CLIP_PRE_SECONDS"), 5, minimum=0
            ),
            alert_clip_post_seconds=_parse_int(
                os.getenv("ALERT_CLIP_POST_SECONDS"), 5, minimum=1
            ),
            gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip(),
            gemini_model=(os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip(),
            gemini_gate_alerts=_parse_bool(os.getenv("GEMINI_GATE_ALERTS"), False),
            patrol_enabled=_parse_bool(os.getenv("PATROL_ENABLED"), True),
            patrol_schedule=(os.getenv("PATROL_SCHEDULE") or "24x7").strip(),
            patrol_dwell_seconds=_parse_float(
                os.getenv("PATROL_DWELL_SECONDS"), 60.0, minimum=10.0
            ),
            patrol_step_seconds=_parse_float(
                os.getenv("PATROL_STEP_SECONDS"), 1.2, minimum=0.3
            ),
            patrol_stops=_parse_int(os.getenv("PATROL_STOPS"), 3, minimum=2),
            rtsp_url=(os.getenv("RTSP_URL") or "").strip(),
            onvif_host=(os.getenv("ONVIF_HOST") or "").strip(),
            onvif_port=_parse_int(os.getenv("ONVIF_PORT"), 8000, minimum=1),
            onvif_username=(os.getenv("ONVIF_USERNAME") or "admin").strip(),
            onvif_password=(os.getenv("ONVIF_PASSWORD") or "").strip(),
            timezone=(os.getenv("TIMEZONE") or "Asia/Kolkata").strip(),
            data_dir=Path(os.getenv("DATA_DIR") or "./data"),
            log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
        )
