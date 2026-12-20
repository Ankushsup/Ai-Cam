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
    assert {"status", "snap", "clip", "arm", "disarm", "record", "login", "patrol"}.issubset(
        notifier._handlers.keys()
    )
