"""Unit tests for Ezykam protocol helpers, session safety, and stream resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_cam.ezykam.auth import load_session, save_session
from ai_cam.ezykam.client import EzykamClient
from ai_cam.ezykam.discovery import discover_with_retry
from ai_cam.ezykam.errors import SessionExpiredError
from ai_cam.ezykam.models import AuthSession, QrChallenge
from ai_cam.ezykam.mqtt import (
    DEFAULT_BROKER_HOST,
    extract_broker_host,
    normalise_inbound_candidate,
    should_signal_candidate,
)
from ai_cam.ezykam.redact import redact
from ai_cam.ezykam.webrtc import CODEC_H264, CODEC_HEVC, resolve_profile


def test_session_roundtrip_and_secret_redaction(tmp_path: Path) -> None:
    sess = AuthSession(
        sid="super_secret_sid_value_12345",
        csrf_token="super_secret_csrf",
        uid="uid_secret",
        mqtt_url_cpplus="m1-cube.cppluscloud.com",
    )
    rendered = repr(sess)
    assert "super_secret_sid_value_12345" not in rendered
    assert "super_secret_csrf" not in rendered
    assert "uid_secret" not in rendered

    session_file = tmp_path / "session.json"
    save_session(session_file, sess)
    loaded = load_session(session_file)
    assert loaded is not None
    assert loaded.sid == sess.sid
    assert loaded.mqtt_url_cpplus == "m1-cube.cppluscloud.com"


def test_qr_challenge_token_expiry_parsing() -> None:
    token = "EU1700000000000" + ("A" * 26) + "1700000300000" + "01"
    ch = QrChallenge.from_token(token)
    assert ch.created_at is not None
    assert ch.expires_at is not None
    assert int((ch.expires_at - ch.created_at).total_seconds()) == 300


def test_mqtt_host_extraction_and_candidate_filter() -> None:
    assert extract_broker_host("") == DEFAULT_BROKER_HOST
    assert extract_broker_host("m1-cube.cppluscloud.com") == "m1-cube.cppluscloud.com"
    assert extract_broker_host("wss://m2.cppluscloud.com:443/mqtt") == "m2.cppluscloud.com"
    assert should_signal_candidate("candidate:1 1 udp 123 1.2.3.4 5000 typ srflx") is True
    assert should_signal_candidate("candidate:2 1 udp 123 abc.local 5000 typ host") is False
    assert normalise_inbound_candidate("a=candidate:1 1 udp") == "candidate:1 1 udp"


def test_resolve_profile_falls_back_from_hevc_to_h264() -> None:
    rtc_cfg = {
        "skill": json.dumps(
            {
                "videos": [
                    {"streamType": 2, "codecType": CODEC_HEVC, "width": 2304, "height": 1296},
                    {"streamType": 4, "codecType": CODEC_H264, "width": 640, "height": 360},
                ]
            }
        )
    }
    chosen = resolve_profile(rtc_cfg, requested="main", require_h264=True)
    assert chosen.name == "sub"
    assert chosen.codec == "H264"
    assert (chosen.width, chosen.height) == (640, 360)


def test_redact_strips_turn_credentials() -> None:
    payload = {
        "p2pConfig": {
            "auth": "top_secret_auth",
            "ices": [
                {
                    "urls": "turn:192.0.2.1:3478",
                    "username": "turn_user",
                    "credential": "turn_pass",
                }
            ],
        }
    }
    safe = redact(payload)
    dumped = json.dumps(safe)
    assert "top_secret_auth" not in dumped
    assert "turn_user" not in dumped
    assert "turn_pass" not in dumped
    assert "turn:192.0.2.1:3478" in dumped


async def test_discover_with_retry_survives_single_blip(monkeypatch) -> None:
    client = EzykamClient(auth=AuthSession(sid="abc"))
    calls = 0

    async def fake_request(path: str, payload=None, **_kwargs):
        nonlocal calls
        if path == "/api/customized/common/homeList":
            calls += 1
            if calls == 1:
                raise SessionExpiredError("transient blip", path=path, status=401)
            return [{"gid": "g1", "name": "Village Home"}]
        if path == "/api/customized/app/info":
            return {"devIdPrefix": "be"}
        if path == "/api/customized/common/roomList":
            return [{"devId": "be12345", "name": "Gate Cam", "cloudOnline": True}]
        if path == "/api/customized/playback/shareList":
            return []
        return {}

    monkeypatch.setattr(client, "request", fake_request)
    try:
        res = await discover_with_retry(client, delay=0.01, attempts=2)
        assert res.camera_count == 1
        assert res.cameras[0].name == "Gate Cam"
    finally:
        await client.close()


async def test_discover_with_retry_raises_on_persistent_expiry(monkeypatch) -> None:
    client = EzykamClient(auth=AuthSession(sid="expired"))

    async def fake_request(path: str, payload=None, **_kwargs):
        if path == "/api/customized/app/info":
            raise SessionExpiredError("expired", path=path, status=401)
        raise SessionExpiredError("expired", path=path, status=401)

    monkeypatch.setattr(client, "request", fake_request)
    try:
        with pytest.raises(SessionExpiredError):
            await discover_with_retry(client, delay=0.01, attempts=2)
    finally:
        await client.close()
