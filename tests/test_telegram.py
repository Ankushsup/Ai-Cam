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
