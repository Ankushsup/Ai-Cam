"""Async Telegram Bot API client for fast suspect alerts and remote control."""

from __future__ import annotations

import asyncio
import html
import json
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import aiohttp

_LOGGER = logging.getLogger(__name__)

CommandHandler = Callable[[str, str], Awaitable[str | None]]
CallbackHandler = Callable[
    [str, int | None, str], Awaitable[tuple[str | None, dict[str, Any] | None]]
]


class TelegramNotifier:
    """Lightweight async Telegram Bot API wrapper with command polling."""

    def __init__(
        self,
        *,
        bot_token: str,
        default_chat_id: str,
        allowed_chat_ids: set[str] | None = None,
        session: aiohttp.ClientSession | None = None,
        on_paired: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.bot_token = bot_token.strip()
        self.default_chat_id = default_chat_id.strip()
        self.allowed_chat_ids = set(allowed_chat_ids or set())
        if self.default_chat_id:
            self.allowed_chat_ids.add(self.default_chat_id)

        self._session = session
        self._owns_session = session is None
        self.on_paired = on_paired
        self._base_url = f"https://api.telegram.org/bot{self.bot_token}"
        self._handlers: dict[str, CommandHandler] = {}
        self._callback_handlers: dict[str, CallbackHandler] = {}
        self._poll_task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._offset: int = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.default_chat_id)

    def register_command(self, command: str, handler: CommandHandler) -> None:
        cmd = command.lstrip("/").lower()
        self._handlers[cmd] = handler

    def register_callback(self, prefix: str, handler: CallbackHandler) -> None:
        self._callback_handlers[prefix] = handler

    def _sanitize_error(self, exc: BaseException) -> str:
        msg = str(exc)
        if self.bot_token:
            msg = msg.replace(self.bot_token, "<redacted>")
        return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__

    async def _broadcast(self, send: Callable[[str], Awaitable[bool]]) -> bool:
        recipients = sorted((self.allowed_chat_ids | {self.default_chat_id}) - {""})
        if not recipients:
            return False
        results = await asyncio.gather(
            *(send(target) for target in recipients), return_exceptions=True
        )
        accepted = sum(result is True for result in results)
        _LOGGER.info("Telegram broadcast accepted by %d/%d chats", accepted, len(results))
        return accepted == len(results)

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=45.0, connect=10.0)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        return self._session

    async def close(self) -> None:
        await self.stop_polling()
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()

    async def send_message(
        self,
        text: str,
        *,
        chat_id: str | None = None,
        broadcast: bool = False,
    ) -> bool:
        if broadcast and chat_id is None:
            return await self._broadcast(
                lambda target: self.send_message(text, chat_id=target)
            )
        target = chat_id or self.default_chat_id
        if not self.bot_token or not target:
            return False
        payload = {
            "chat_id": target,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        return await self._post_json("sendMessage", payload)

    async def send_photo(
        self,
        photo_bytes: bytes,
        *,
        caption: str = "",
        filename: str = "snapshot.jpg",
        chat_id: str | None = None,
        broadcast: bool = False,
        reply_markup: dict[str, Any] | None = None,
    ) -> bool:
        if broadcast and chat_id is None:
            return await self._broadcast(
                lambda target: self.send_photo(
                    photo_bytes,
                    caption=caption,
                    filename=filename,
                    chat_id=target,
                    reply_markup=reply_markup,
                )
            )
        target = chat_id or self.default_chat_id
        if not self.bot_token or not target:
            return False
        form = aiohttp.FormData()
        form.add_field("chat_id", target)
        if caption:
            form.add_field("caption", caption[:1024])
            form.add_field("parse_mode", "HTML")
        if reply_markup is not None:
            form.add_field("reply_markup", json.dumps(reply_markup))
        form.add_field("photo", photo_bytes, filename=filename, content_type="image/jpeg")
        return await self._post_form("sendPhoto", form)

    async def answer_callback_query(
        self,
        callback_query_id: str,
        *,
        text: str = "",
        show_alert: bool = False,
    ) -> bool:
        if not self.bot_token or not callback_query_id:
            return False
        payload: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text[:200]
        if show_alert:
            payload["show_alert"] = True
        return await self._post_json("answerCallbackQuery", payload)

    async def edit_message_reply_markup(
        self,
        *,
        chat_id: str,
        message_id: int,
        reply_markup: dict[str, Any] | None = None,
    ) -> bool:
        if not self.bot_token or not chat_id:
            return False
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "reply_markup": reply_markup if reply_markup is not None else {"inline_keyboard": []},
        }
        return await self._post_json("editMessageReplyMarkup", payload)

    async def send_video(
        self,
        video_path: Path,
        *,
        caption: str = "",
        chat_id: str | None = None,
        broadcast: bool = False,
    ) -> bool:
        if not self.bot_token or not video_path.exists():
            return False
        if not broadcast and not (chat_id or self.default_chat_id):
            return False
        data = await asyncio.to_thread(video_path.read_bytes)
        if broadcast and chat_id is None:
            return await self._broadcast(
                lambda target: self._send_video_bytes(
                    data, video_path.name, caption=caption, chat_id=target
                )
            )
        return await self._send_video_bytes(
            data, video_path.name, caption=caption, chat_id=chat_id
        )

    async def _send_video_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        caption: str = "",
        chat_id: str | None = None,
    ) -> bool:
        target = chat_id or self.default_chat_id
        if not self.bot_token or not target:
            return False
        form = aiohttp.FormData()
        form.add_field("chat_id", target)
        form.add_field("supports_streaming", "true")
        if caption:
            form.add_field("caption", caption[:1024])
            form.add_field("parse_mode", "HTML")
        form.add_field(
            "video",
            data,
            filename=filename,
            content_type="video/mp4",
        )
        return await self._post_form("sendVideo", form)

    async def _post_json(self, method: str, payload: dict[str, Any]) -> bool:
        session = self._get_session()
        try:
            async with session.post(f"{self._base_url}/{method}", json=payload) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    _LOGGER.warning("Telegram %s HTTP %s: %s", method, resp.status, body[:200])
                    return False
                data = await resp.json()
                return bool(data.get("ok"))
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            _LOGGER.warning("Telegram %s failed: %s", method, self._sanitize_error(exc))
            return False

    async def _post_form(self, method: str, form: aiohttp.FormData) -> bool:
        session = self._get_session()
        try:
            async with session.post(f"{self._base_url}/{method}", data=form) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    _LOGGER.warning("Telegram %s HTTP %s: %s", method, resp.status, body[:200])
                    return False
                data = await resp.json()
                return bool(data.get("ok"))
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            _LOGGER.warning("Telegram %s failed: %s", method, self._sanitize_error(exc))
            return False

    async def start_polling(self) -> None:
        if not self.bot_token:
            return
        if self._poll_task is not None and not self._poll_task.done():
            return
        self._stop.clear()
        self._poll_task = asyncio.create_task(self._poll_loop(), name="telegram-poll")

    async def stop_polling(self) -> None:
        self._stop.set()
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None

    async def _poll_loop(self) -> None:
        session = self._get_session()
        while not self._stop.is_set():
            try:
                params = {
                    "timeout": 25,
                    "offset": self._offset,
                    "allowed_updates": '["message","callback_query"]',
                }
                async with session.get(
                    f"{self._base_url}/getUpdates", params=params
                ) as resp:
                    if resp.status != 200:
                        await asyncio.sleep(5)
                        continue
                    data = await resp.json()
                if not data.get("ok"):
                    await asyncio.sleep(5)
                    continue
                for update in data.get("result") or []:
                    update_id = int(update.get("update_id", 0))
                    self._offset = max(self._offset, update_id + 1)
                    await self._handle_update(update)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Telegram poll error: %s", self._sanitize_error(exc))
                await asyncio.sleep(5)

    async def _handle_callback_query(self, cb: dict[str, Any]) -> None:
        cb_id = str(cb.get("id") or "")
        data = str(cb.get("data") or "")
        msg = cb.get("message") if isinstance(cb.get("message"), dict) else {}
        chat = (msg.get("chat") or {}) if isinstance(msg, dict) else {}
        chat_id = str(chat.get("id") or (cb.get("from") or {}).get("id") or "")
        raw_mid = msg.get("message_id") if isinstance(msg, dict) else None
        message_id = int(raw_mid) if isinstance(raw_mid, int) else None

        if not chat_id or (self.allowed_chat_ids and chat_id not in self.allowed_chat_ids):
            _LOGGER.warning("Ignored Telegram callback from unauthorized chat %s", chat_id)
            await self.answer_callback_query(cb_id, text="Unauthorized", show_alert=True)
            return

        matched = [
            (prefix, fn)
            for prefix, fn in self._callback_handlers.items()
            if data.startswith(prefix)
        ]
        if not matched:
            await self.answer_callback_query(cb_id)
            return
        _prefix, handler = max(matched, key=lambda item: len(item[0]))
        try:
            toast, new_markup = await handler(chat_id, message_id, data)
            await self.answer_callback_query(cb_id, text=toast or "")
            if message_id is not None and new_markup is not None:
                await self.edit_message_reply_markup(
                    chat_id=chat_id, message_id=message_id, reply_markup=new_markup
                )
        except Exception as exc:
            _LOGGER.exception("Callback handler failed for %s", data[:32])
            await self.answer_callback_query(
                cb_id, text=self._sanitize_error(exc), show_alert=True
            )

    async def _handle_update(self, update: dict[str, Any]) -> None:
        cb = update.get("callback_query")
        if isinstance(cb, dict):
            await self._handle_callback_query(cb)
            return

        msg = update.get("message")
        if not isinstance(msg, dict):
            return
        chat = msg.get("chat") or {}
        chat_id = str(chat.get("id") or "")
        chat_type = chat.get("type")
        text = str(msg.get("text") or "").strip()
        if not chat_id or not text:
            return

        # Returning the requesting private chat's own ID never grants camera access.
        if chat_type == "private" and text.split()[0].split("@")[0].lower() == "/id":
            await self.send_message(f"Your Telegram Chat ID: <code>{chat_id}</code>", chat_id=chat_id)
            return

        if not self.allowed_chat_ids and not self.default_chat_id:
            if self.on_paired is not None:
                if chat_type not in {None, "private"}:
                    _LOGGER.warning("Ignored auto-pair attempt from non-private chat %s", chat_id)
                    return
                self.default_chat_id = chat_id
                self.allowed_chat_ids.add(chat_id)
                await self.on_paired(chat_id)
                if not text.startswith("/") or text.split(" ", 1)[0].split("@", 1)[0].lower() in {
                    "/start",
                    "/id",
                }:
                    handler = self._handlers.get("help")
                    if handler is not None:
                        reply = await handler(chat_id, "")
                        if reply:
                            await self.send_message(reply, chat_id=chat_id)
                    return
            else:
                if text.startswith("/"):
                    cmd_token = text[1:].partition(" ")[0]
                    cmd = cmd_token.split("@", 1)[0].lower()
                    if cmd == "id" and chat_type in {None, "private"}:
                        await self.send_message(
                            f"Your Telegram Chat ID: <code>{chat_id}</code>", chat_id=chat_id
                        )
                return

        if not text.startswith("/"):
            return

        cmd_token, _, arg = text[1:].partition(" ")
        cmd = cmd_token.split("@", 1)[0].lower()

        if self.allowed_chat_ids and chat_id not in self.allowed_chat_ids:
            _LOGGER.warning("Ignored Telegram command /%s from unauthorized chat %s", cmd, chat_id)
            return

        handler = self._handlers.get(cmd)
        if handler is None:
            await self.send_message(
                "Unknown command. Try /status, /snap, /clip, /arm, /disarm, /record, or /login.",
                chat_id=chat_id,
            )
            return

        try:
            reply = await handler(chat_id, arg.strip())
            if reply:
                await self.send_message(reply, chat_id=chat_id)
        except Exception as exc:
            _LOGGER.exception("Command /%s failed", cmd)
            await self.send_message(
                f"Command /{html.escape(cmd)} failed: {html.escape(self._sanitize_error(exc))}",
                chat_id=chat_id,
            )
