"""Tests for environment configuration parsing."""

from __future__ import annotations

from pathlib import Path

from ai_cam.config import AppConfig


def test_config_defaults_and_env_override(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "TELEGRAM_BOT_TOKEN=tok_123",
                "TELEGRAM_CHAT_ID=111222",
                "TELEGRAM_ALLOWED_CHAT_IDS=333444, 555666",
                "RECORDING_MODE=schedule",
                "RECORDING_SCHEDULE=21:30-05:30",
                "AI_TARGET_CLASSES=person,car",
                "AI_STATIC_CONFIDENCE=0.65",
                "AI_STATIONARY_SUPPRESS_SECONDS=30",
                "AI_MIN_PERSON_HEIGHT_RATIO=0.14",
                "AI_MIN_PERSON_AREA_RATIO=0.004",
                "MAX_STORAGE_GB=25",
                "TIMEZONE=Asia/Kolkata",
                f"DATA_DIR={tmp_path / 'data'}",
            ]
        ),
        encoding="utf-8",
    )
    for key in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_ALLOWED_CHAT_IDS",
        "RECORDING_MODE",
        "RECORDING_SCHEDULE",
        "AI_TARGET_CLASSES",
        "AI_STATIC_CONFIDENCE",
        "AI_STATIONARY_SUPPRESS_SECONDS",
        "AI_MIN_PERSON_HEIGHT_RATIO",
        "AI_MIN_PERSON_AREA_RATIO",
        "MAX_STORAGE_GB",
        "TIMEZONE",
        "DATA_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = AppConfig.from_env(env_file)
    assert cfg.telegram_bot_token == "tok_123"
    assert cfg.authorized_chat_ids == {"111222", "333444", "555666"}
    assert cfg.recording_mode == "schedule"
    assert cfg.recording_schedule == "21:30-05:30"
    assert cfg.ai_target_classes == ("person", "car")
    assert cfg.ai_static_confidence == 0.65
    assert cfg.ai_stationary_suppress_seconds == 30.0
    assert cfg.ai_min_person_height_ratio == 0.14
    assert cfg.ai_min_person_area_ratio == 0.004
    assert cfg.max_storage_gb == 25.0
    assert cfg.tzinfo.key == "Asia/Kolkata"
    assert cfg.session_path == tmp_path / "data" / "session" / "ezykam_session.json"


def test_cli_parse_args_and_source_wiring(tmp_path: Path) -> None:
    from ai_cam.main import _register_bot_commands, parse_args
    from ai_cam.notifier import TelegramNotifier
    from ai_cam.sources import EzykamCloudSource

    env_path = tmp_path / "custom.env"
    args = parse_args(["--env", str(env_path)])
    assert args.env == env_path

    cfg = AppConfig(data_dir=tmp_path / "data")
    notifier = TelegramNotifier(bot_token="123:abc", default_chat_id="999")
    source = EzykamCloudSource(config=cfg, notifier=notifier)
    _register_bot_commands(notifier, source)
    assert {
        "status",
        "snap",
        "clip",
        "arm",
        "disarm",
        "ignore",
        "record",
        "login",
        "patrol",
    }.issubset(notifier._handlers.keys())


async def test_cli_ignore_command_wiring(tmp_path: Path, monkeypatch) -> None:
    from ai_cam.ai.detector import Detection
    from ai_cam.ai.motion import MotionDetector
    from ai_cam.ai.pipeline import SurveillancePipeline
    from ai_cam.ezykam.models import Camera
    from ai_cam.main import _register_bot_commands
    from ai_cam.notifier import TelegramNotifier
    from ai_cam.recorder.video_recorder import VideoRecorder
    from ai_cam.sources.ezykam_source import EzykamCloudSource, _ManagedCamera

    cfg = AppConfig(data_dir=tmp_path / "data")
    notifier = TelegramNotifier(bot_token="123:abc", default_chat_id="999")
    source = EzykamCloudSource(config=cfg, notifier=notifier)
    _register_bot_commands(notifier, source)

    class _Det:
        name = "yolo"

        def detect(self, _frame):
            return []

    pipeline = SurveillancePipeline(
        camera_id="c1",
        camera_name="Gate",
        detector=_Det(),
        motion_detector=MotionDetector(),
        timezone=cfg.tzinfo,
    )
    pipeline._last_alert_context = ("", [Detection("person", 0.7, (10, 10, 80, 180))])
    pipeline._last_alert_at = 100.0
    rec = VideoRecorder(
        camera_id="c1",
        camera_name="Gate",
        recordings_dir=cfg.recordings_dir,
        alerts_dir=cfg.alerts_dir,
        timezone=cfg.tzinfo,
    )
    source._cameras["c1"] = _ManagedCamera(
        camera=Camera(device_id="c1", name="Gate"),
        recorder=rec,
        pipeline=pipeline,
    )

    replies: list[str] = []

    async def fake_send(text: str, *, chat_id: str | None = None) -> bool:
        replies.append(text)
        return True

    monkeypatch.setattr(notifier, "send_message", fake_send)
    await notifier._handle_update({"message": {"chat": {"id": 999}, "text": "/ignore 4"}})
    assert "4h" in replies[-1]
    assert len(pipeline._ignored_zones) == 1

    await notifier._handle_update({"message": {"chat": {"id": 999}, "text": "/ignore clear"}})
    assert "Cleared 1" in replies[-1]
    assert pipeline._ignored_zones == []
    await notifier.close()
