"""Unit tests for Telegram command authorization and alerting."""

from __future__ import annotations

from ai_cam.notifier.telegram_bot import TelegramNotifier


async def test_telegram_command_auth_and_dispatch(monkeypatch) -> None:
    notifier = TelegramNotifier(
        bot_token="123:abc",
        default_chat_id="999",
        allowed_chat_ids={"999"},
    )
    sent: list[tuple[str, str]] = []

    async def fake_send(text: str, *, chat_id: str | None = None) -> bool:
        sent.append((chat_id or "", text))
        return True

    monkeypatch.setattr(notifier, "send_message", fake_send)

    async def handle_arm(_chat_id: str, _arg: str) -> str:
        return "ARMED"

    notifier.register_command("arm", handle_arm)

    # Unauthorized chat must be ignored
    await notifier._handle_update(
        {"update_id": 1, "message": {"chat": {"id": 888}, "text": "/arm"}}
    )
    assert sent == []

    # Authorized chat runs command
    await notifier._handle_update(
        {"update_id": 2, "message": {"chat": {"id": 999}, "text": "/arm@my_bot"}}
    )
    assert sent == [("999", "ARMED")]
    await notifier.close()


async def test_telegram_id_discovery_when_unconfigured(monkeypatch) -> None:
    notifier = TelegramNotifier(bot_token="123:abc", default_chat_id="")
    sent: list[tuple[str, str]] = []

    async def fake_send(text: str, *, chat_id: str | None = None) -> bool:
        sent.append((chat_id or "", text))
        return True

    monkeypatch.setattr(notifier, "send_message", fake_send)
    await notifier._handle_update(
        {"update_id": 1, "message": {"chat": {"id": 777111}, "text": "/id"}}
    )
    assert len(sent) == 1
    assert "777111" in sent[0][1]
    await notifier.close()


async def test_telegram_auto_pairing_locks_to_first_chat(monkeypatch) -> None:
    paired: list[str] = []

    async def on_paired(cid: str) -> None:
        paired.append(cid)

    notifier = TelegramNotifier(
        bot_token="123:abc",
        default_chat_id="",
        on_paired=on_paired,
    )
    sent: list[tuple[str, str]] = []

    async def fake_send(text: str, *, chat_id: str | None = None) -> bool:
        sent.append((chat_id or "", text))
        return True

    monkeypatch.setattr(notifier, "send_message", fake_send)

    async def handle_status(_cid: str, _arg: str) -> str:
        return "STATUS_OK"

    notifier.register_command("status", handle_status)

    await notifier._handle_update(
        {"update_id": 1, "message": {"chat": {"id": 555}, "text": "/start"}}
    )
    assert paired == ["555"]
    assert notifier.default_chat_id == "555"

    # Second chat must be rejected after pairing
    await notifier._handle_update(
        {"update_id": 2, "message": {"chat": {"id": 666}, "text": "/status"}}
    )
    assert sent == []

    # Paired chat works
    await notifier._handle_update(
        {"update_id": 3, "message": {"chat": {"id": 555}, "text": "/status"}}
    )
    assert sent == [("555", "STATUS_OK")]
    await notifier.close()


async def test_telegram_group_chat_cannot_auto_pair_and_private_id_is_safe(monkeypatch) -> None:
    paired: list[str] = []

    async def on_paired(cid: str) -> None:
        paired.append(cid)

    notifier = TelegramNotifier(
        bot_token="123:abc",
        default_chat_id="",
        on_paired=on_paired,
    )
    sent: list[tuple[str, str]] = []

    async def fake_send(text: str, *, chat_id: str | None = None) -> bool:
        sent.append((chat_id or "", text))
        return True

    monkeypatch.setattr(notifier, "send_message", fake_send)

    # Group chat must not auto-pair
    await notifier._handle_update(
        {"update_id": 1, "message": {"chat": {"id": -100123, "type": "group"}, "text": "/start"}}
    )
    assert paired == []
    assert notifier.default_chat_id == ""

    # Private /id replies with ID without pairing/authorizing
    await notifier._handle_update(
        {"update_id": 2, "message": {"chat": {"id": 777, "type": "private"}, "text": "/id"}}
    )
    assert paired == []
    assert sent == [("777", "Your Telegram Chat ID: <code>777</code>")]
    await notifier.close()


async def test_telegram_broadcast_fanout_and_sanitized_errors(
    tmp_path, monkeypatch, caplog
) -> None:
    import aiohttp

    notifier = TelegramNotifier(
        bot_token="999:secret_bot_token",
        default_chat_id="111",
        allowed_chat_ids={"111", "222"},
    )
    sent_json: list[tuple[str, str, str]] = []

    async def fake_post_json(method: str, payload: dict) -> bool:
        sent_json.append((method, str(payload["chat_id"]), str(payload["text"])))
        return True

    monkeypatch.setattr(notifier, "_post_json", fake_post_json)
    assert await notifier.send_message("Alert!", broadcast=True) is True
    assert [(m, cid) for m, cid, _ in sent_json] == [
        ("sendMessage", "111"),
        ("sendMessage", "222"),
    ]

    sent_form: list[tuple[str, str]] = []

    async def fake_post_form(method: str, form: aiohttp.FormData) -> bool:
        fields = {field[0]["name"]: field[2] for field in form._fields}
        sent_form.append((method, str(fields["chat_id"])))
        return str(fields["chat_id"]) != "222"

    monkeypatch.setattr(notifier, "_post_form", fake_post_form)
    clip = tmp_path / "alert.mp4"
    clip.write_bytes(b"video-bytes")
    # 222 returns False -> broadcast returns False, but still sends to 111 and 222
    assert await notifier.send_video(clip, broadcast=True) is False
    assert sent_form == [("sendVideo", "111"), ("sendVideo", "222")]

    # Command failure escapes HTML and redacts bot token
    async def broken_cmd(_cid: str, _arg: str) -> str:
        raise RuntimeError("<boom> https://api.telegram.org/bot999:secret_bot_token/send")

    notifier.register_command("boom", broken_cmd)
    sent_json.clear()
    await notifier._handle_update(
        {"update_id": 10, "message": {"chat": {"id": 111, "type": "private"}, "text": "/boom"}}
    )
    assert len(sent_json) == 1
    reply = sent_json[0][2]
    assert "&lt;boom&gt;" in reply
    assert "999:secret_bot_token" not in reply

    # Restore real _post_json and verify aiohttp errors redact bot token in logs
    monkeypatch.undo()

    class _FailSession:
        closed = False

        def post(self, *_args, **_kwargs):
            raise aiohttp.ClientError(
                "failed calling https://api.telegram.org/bot999:secret_bot_token/sendMessage"
            )

    notifier._session = _FailSession()  # type: ignore[assignment]
    notifier._owns_session = False
    caplog.clear()
    assert await notifier.send_message("hi", chat_id="111") is False
    assert "999:secret_bot_token" not in caplog.text
    assert "<redacted>" in caplog.text
    await notifier.close()
