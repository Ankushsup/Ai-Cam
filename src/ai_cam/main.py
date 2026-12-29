"""Main entrypoint and CLI for Ai-Cam surveillance daemon."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from .config import AppConfig
from .ezykam import use_compatible_event_loop
from .notifier import TelegramNotifier
from .sources import EzykamCloudSource, RtspOnvifSource

_LOGGER = logging.getLogger("ai_cam")


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Keep noisy third-party loggers reasonable
    logging.getLogger("aioice").setLevel(logging.WARNING)
    logging.getLogger("aiortc").setLevel(logging.WARNING)


def _register_bot_commands(
    notifier: TelegramNotifier,
    source: EzykamCloudSource,
) -> None:
    async def cmd_help(_chat_id: str, _arg: str) -> str:
        return (
            "🛡️ <b>Ai-Cam Commands</b>\n"
            "/status — Camera, stream, recording, patrol &amp; AI status\n"
            "/snap — Instant live photo from camera\n"
            "/clip — Capture and send a short live video clip\n"
            "/move <code>left|right|up|down</code> — Rotate camera &amp; snap\n"
            "/patrol <code>on|off</code> — Enable or pause 24/7 auto-rotate\n"
            "/arm / /disarm — Enable or pause AI suspect alerts\n"
            "/ignore [hours|clear] — Mute/unmute the last false-alarm spot\n"
            "/record <code>24x7|schedule|event|off</code> — Switch recording mode\n"
            "/login — Send fresh QR code to connect/renew ezyKam+"
        )

    async def cmd_status(_chat_id: str, _arg: str) -> str:
        return source.format_status_text()

    async def cmd_snap(chat_id: str, _arg: str) -> str | None:
        ok = await source.send_snapshot(chat_id)
        if not ok:
            return "⏳ No live frame available yet — camera may be connecting."
        return None

    async def cmd_clip(chat_id: str, _arg: str) -> str | None:
        await notifier.send_message("🎬 Recording live clip...", chat_id=chat_id)
        ok = await source.send_live_clip(chat_id)
        if not ok:
            return "⏳ No live frames available yet to build a clip."
        return None

    async def cmd_arm(_chat_id: str, _arg: str) -> str:
        source.set_ai_enabled(True)
        return "✅ AI suspect alerts <b>ARMED</b>."

    async def cmd_disarm(_chat_id: str, _arg: str) -> str:
        source.set_ai_enabled(False)
        return "⏸️ AI suspect alerts <b>PAUSED</b> (recording unchanged)."

    async def cmd_record(_chat_id: str, arg: str) -> str:
        mode = arg.strip().lower()
        if mode not in {"24x7", "schedule", "event", "off"}:
            return (
                f"Current mode: <b>{source.config.recording_mode}</b>\n"
                "Usage: <code>/record 24x7</code>, <code>/record schedule</code>, "
                "<code>/record event</code>, or <code>/record off</code>"
            )
        source.set_recording_mode(mode)
        return f"🎥 Recording mode set to <b>{mode}</b>."

    async def cmd_login(chat_id: str, _arg: str) -> str | None:
        asyncio.create_task(source.trigger_qr_login(chat_id=chat_id), name="tg-qr-login")
        return None

    async def cmd_patrol(_chat_id: str, arg: str) -> str:
        action = arg.strip().lower()
        summary_fn = getattr(source, "format_patrol_text", None)
        if action in {"on", "start", "enable"}:
            source.set_patrol_enabled(True)
            msg = (
                f"🔄 Guard patrol <b>ENABLED</b> "
                f"(base dwell {source.config.patrol_dwell_seconds:.0f}s)."
            )
            if callable(summary_fn):
                msg += f"\n\n{summary_fn()}"
            return msg
        if action in {"off", "stop", "pause", "disable"}:
            source.set_patrol_enabled(False)
            return "⏸️ Auto-rotate patrol <b>PAUSED</b>."
        if callable(summary_fn):
            return summary_fn()
        state = "ON" if source.config.patrol_enabled else "OFF"
        return (
            f"🔄 <b>Auto-Rotate Patrol: {state}</b>\n"
            f"• Schedule: <code>{source.config.patrol_schedule}</code>\n"
            f"• Dwell: {source.config.patrol_dwell_seconds:.0f}s per angle ({source.config.patrol_stops} stops)\n"
            "Usage: <code>/patrol on</code> or <code>/patrol off</code>"
        )

    async def cmd_move(chat_id: str, arg: str) -> str | None:
        parts = arg.strip().split()
        if not parts:
            return "Usage: <code>/move left</code>, <code>/move right</code>, <code>/move up</code>, or <code>/move down</code>"
        direction = parts[0].upper()
        duration = 1.0
        if len(parts) > 1:
            try:
                duration = max(0.2, min(4.0, float(parts[1])))
            except ValueError:
                pass
        try:
            moved = await source.move_camera(direction, duration=duration)
        except ValueError:
            return "Valid directions: <code>left</code>, <code>right</code>, <code>up</code>, <code>down</code>"
        if not moved:
            return "⏳ No active camera connected."
        await asyncio.sleep(1.0)
        await source.send_snapshot(chat_id)
        return None

    async def cmd_ignore(_chat_id: str, arg: str) -> str:
        clean = arg.strip().lower()
        if clean in {"clear", "reset", "off"}:
            cleared = source.clear_ignored_zones()
            return f"🧹 Cleared {cleared} ignored false-alarm zone(s)."
        hours = 6.0
        if clean:
            try:
                hours = max(0.5, min(72.0, float(clean)))
            except ValueError:
                return "Usage: <code>/ignore</code> [hours] or <code>/ignore clear</code>"
        ignore_fn = getattr(source, "ignore_last_alert", None)
        count = ignore_fn(ttl_seconds=hours * 3600.0) if callable(ignore_fn) else 0
        if not count:
            return "ℹ️ No recent alert to ignore."
        return (
            f"🙈 Muted the last false-alarm spot for {hours:g}h. "
            "Use <code>/ignore clear</code> to undo."
        )

    for name, fn in (
        ("start", cmd_help),
        ("help", cmd_help),
        ("status", cmd_status),
        ("snap", cmd_snap),
        ("clip", cmd_clip),
        ("arm", cmd_arm),
        ("disarm", cmd_disarm),
        ("ignore", cmd_ignore),
        ("record", cmd_record),
        ("login", cmd_login),
        ("patrol", cmd_patrol),
        ("move", cmd_move),
    ):
        notifier.register_command(name, fn)

    fb_handler = getattr(source, "handle_feedback_callback", None)
    if callable(fb_handler):
        notifier.register_callback("fb:", fb_handler)


async def run_daemon(config: AppConfig) -> int:
    _configure_logging(config.log_level)

    paired_chat_path = config.data_dir / "session" / "telegram_chat_id.txt"
    if not config.telegram_chat_id and paired_chat_path.exists():
        saved_chat = paired_chat_path.read_text(encoding="utf-8").strip()
        if saved_chat:
            config.telegram_chat_id = saved_chat
            _LOGGER.info("Loaded paired Telegram chat ID (%s)", saved_chat)

    if config.camera_source == "rtsp_onvif":
        rtsp_source = RtspOnvifSource(config=config)
        await rtsp_source.start()
        return 0

    notifier = TelegramNotifier(
        bot_token=config.telegram_bot_token,
        default_chat_id=config.telegram_chat_id,
        allowed_chat_ids=config.authorized_chat_ids,
    )

    source = EzykamCloudSource(config=config, notifier=notifier)
    _register_bot_commands(notifier, source)

    async def _on_paired(chat_id: str) -> None:
        config.telegram_chat_id = chat_id
        paired_chat_path.parent.mkdir(parents=True, exist_ok=True)
        paired_chat_path.write_text(chat_id, encoding="utf-8")
        _LOGGER.info("Auto-paired Telegram chat ID: %s", chat_id)
        await notifier.send_message(
            f"✅ <b>Telegram paired!</b> (Chat ID: <code>{chat_id}</code>)",
            chat_id=chat_id,
        )
        source.request_qr_login_if_unauthenticated(chat_id=chat_id)

    notifier.on_paired = _on_paired
    if not notifier.is_configured:
        _LOGGER.info("Send /start to your Telegram bot to pair automatically")

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await notifier.start_polling()
    await source.start()
    _LOGGER.info("Ai-Cam daemon running (source=%s)", config.camera_source)

    try:
        await stop_event.wait()
    finally:
        _LOGGER.info("Shutting down Ai-Cam daemon...")
        await source.stop()
        await notifier.close()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ai-Cam surveillance service")
    parser.add_argument(
        "--env",
        type=Path,
        default=None,
        help="Path to .env file (default: auto-discover .env in working directory)",
    )
    return parser.parse_args(argv)


def cli(argv: list[str] | None = None) -> int:
    use_compatible_event_loop()
    args = parse_args(argv)
    config = AppConfig.from_env(args.env)
    return asyncio.run(run_daemon(config))


if __name__ == "__main__":
    raise SystemExit(cli())
