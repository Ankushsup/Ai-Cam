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


def test_auth_session_age_handles_naive_datetime() -> None:
    from datetime import UTC, datetime

    naive_utc = datetime.now(UTC).replace(tzinfo=None)
    sess = AuthSession(sid="abc", acquired_at=naive_utc)
    assert 0.0 <= sess.age_seconds < 5.0


async def test_ezykam_source_wake_and_single_expiry_guard(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from unittest.mock import AsyncMock

    from ai_cam.config import AppConfig
    from ai_cam.sources.ezykam_source import EzykamCloudSource

    cfg = AppConfig(data_dir=tmp_path, telegram_bot_token="123:tok", telegram_chat_id="111")
    notifier = AsyncMock()
    notifier.is_configured = True
    notifier.default_chat_id = "111"
    source = EzykamCloudSource(config=cfg, notifier=notifier)
    source._client = EzykamClient(auth=AuthSession(sid="expired_sid"))

    # Wake signal set before _sleep_or_wake must not be lost
    source._wake_supervisor.set()
    await asyncio.wait_for(source._sleep_or_wake(30.0), timeout=0.5)

    # Concurrent session expiry triggers only one expiry notification & QR login
    qr_calls = 0

    async def fake_qr(*, chat_id: str | None = None) -> bool:
        nonlocal qr_calls
        qr_calls += 1
        return True

    monkeypatch.setattr(source, "trigger_qr_login", fake_qr)
    try:
        await asyncio.gather(
            source._handle_session_expired(),
            source._handle_session_expired(),
        )
        await asyncio.gather(*list(source._bg_tasks))
        assert notifier.send_message.await_count == 1
        assert notifier.send_message.await_args.kwargs["broadcast"] is True
        assert qr_calls == 1
    finally:
        await source.stop()


async def test_ezykam_source_vision_followup_logs_errors_without_crashing(
    tmp_path: Path, caplog
) -> None:
    from datetime import UTC, datetime
    from unittest.mock import AsyncMock

    from ai_cam.ai.detector import Detection
    from ai_cam.ai.pipeline import SuspectAlert
    from ai_cam.config import AppConfig
    from ai_cam.sources.ezykam_source import EzykamCloudSource

    cfg = AppConfig(data_dir=tmp_path, telegram_bot_token="123:tok", telegram_chat_id="111")
    notifier = AsyncMock()
    notifier.send_message.side_effect = RuntimeError("telegram unreachable")
    source = EzykamCloudSource(config=cfg, notifier=notifier)
    source._vision = AsyncMock()
    source._vision.analyze.return_value = AsyncMock(suspicious=True, summary="Person at door")

    alert = SuspectAlert(
        camera_id="cam1",
        camera_name="Gate",
        timestamp=datetime.now(UTC),
        detections=[Detection("person", 0.9, (1, 1, 50, 100))],
        annotated_jpeg=b"a",
        raw_jpeg=b"r",
        motion_ratio=0.1,
        detector_backend="yolo",
    )
    caplog.clear()
    await source._send_vision_followup(alert)
    assert "Failed to send vision follow-up" in caplog.text


async def test_ezykam_source_refreshes_stale_mqtt_on_signaling_timeouts(
    tmp_path: Path, monkeypatch
) -> None:
    import asyncio
    from unittest.mock import AsyncMock

    from ai_cam.ai.motion import MotionDetector
    from ai_cam.ai.pipeline import SurveillancePipeline
    from ai_cam.config import AppConfig
    from ai_cam.ezykam.errors import EzykamTransportError
    from ai_cam.ezykam.models import Camera
    from ai_cam.recorder.video_recorder import VideoRecorder
    from ai_cam.sources.ezykam_source import EzykamCloudSource, _ManagedCamera

    cfg = AppConfig(data_dir=tmp_path, telegram_bot_token="123:tok", telegram_chat_id="111")
    notifier = AsyncMock()
    source = EzykamCloudSource(config=cfg, notifier=notifier)
    source._client = EzykamClient(auth=AuthSession(sid="valid_sid", mqtt_url_cpplus="m1.example.com"))

    msid_calls = 0

    async def fake_get_msid():
        nonlocal msid_calls
        msid_calls += 1
        return {"msid": f"msid_{msid_calls}", "password": f"pw_{msid_calls}"}

    monkeypatch.setattr(source._client, "get_msid", fake_get_msid)

    created_mqtts = []

    class _FakeMqtt:
        def __init__(self, *, host: str, msid: str, password: str, on_message=None) -> None:
            self.msid = msid
            self.is_connected = True
            self.stopped = False
            created_mqtts.append(self)

        def subscribe(self, topic: str, qos: int = 1) -> None:
            pass

        async def start(self) -> None:
            pass

        async def wait_connected(self, timeout: float = 25.0) -> None:
            pass

        async def stop(self) -> None:
            self.is_connected = False
            self.stopped = True

    monkeypatch.setattr("ai_cam.sources.ezykam_source.EzykamMqttClient", _FakeMqtt)

    starts = 0

    class _FakeWebRtcSession:
        def __init__(self, *, client, mqtt, router, camera, profile, on_video_frame, ice_transport_policy=None):
            self.mqtt = mqtt
            self.end_reason = ""
            self._ended_event = asyncio.Event()

        async def start(self, connect_timeout: float = 35.0) -> None:
            nonlocal starts
            starts += 1
            if starts <= 2:
                raise EzykamTransportError("No SDP answer from cam1 within 20.0s")
            # Third attempt on refreshed MQTT connects, then stops the loop
            source._stop.set()

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("ai_cam.sources.ezykam_source.WebRtcSession", _FakeWebRtcSession)
    real_sleep = asyncio.sleep
    monkeypatch.setattr("ai_cam.sources.ezykam_source.asyncio.sleep", lambda _s: real_sleep(0))

    class _Det:
        name = "yolo"

        def detect(self, _frame):
            return []

    cam = Camera(device_id="cam1", name="Terrace Camera", online=True)
    managed = _ManagedCamera(
        camera=cam,
        recorder=VideoRecorder(
            camera_id="cam1",
            camera_name="Terrace Camera",
            recordings_dir=cfg.recordings_dir,
            alerts_dir=cfg.alerts_dir,
            timezone=cfg.tzinfo,
        ),
        pipeline=SurveillancePipeline(
            camera_id="cam1",
            camera_name="Terrace Camera",
            detector=_Det(),
            motion_detector=MotionDetector(),
            timezone=cfg.tzinfo,
        ),
    )

    try:
        await asyncio.wait_for(source._camera_stream_loop(managed), timeout=2.0)
        assert starts == 3
        assert msid_calls == 2
        assert len(created_mqtts) == 2
        assert created_mqtts[0].stopped is True
        assert created_mqtts[1].msid == "msid_2"
        assert source._consecutive_signaling_timeouts == 0
    finally:
        await source.stop()
