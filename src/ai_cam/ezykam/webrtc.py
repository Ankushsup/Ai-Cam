"""WebRTC live-view sessions for Ezykam cameras.

Adapted from JerryInd/EzyKam-HA-integration (MIT License) with stream-end
signaling so long-running daemons can supervise and reconnect cleanly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .client import EzykamClient
from .errors import EzykamProtocolError, EzykamTransportError
from .models import Camera
from .mqtt import (
    PROTOCOL_SIGNALING,
    TYPE_ANSWER,
    TYPE_CANDIDATE,
    TYPE_DISCONNECT,
    TYPE_OFFER,
    EzykamMqttClient,
    SignalingChannel,
    format_outbound_candidate,
    new_session_id,
    normalise_inbound_candidate,
    should_signal_candidate,
)

_LOGGER = logging.getLogger(__name__)

PROFILE_MAIN = "main"
PROFILE_SUB = "sub"

_SKILL_STREAM_MAIN = 2
_SKILL_STREAM_SUB = 4

CODEC_H264 = 2
CODEC_HEVC = 4

_OFFER_STREAM_TYPE = {_SKILL_STREAM_MAIN: 0, _SKILL_STREAM_SUB: 1}

DEFAULT_CONNECT_TIMEOUT = 30.0
_ANSWER_TIMEOUT = 20.0

_CANDIDATE_TYPE_RE = re.compile(r"\btyp\s+(\w+)")


def _count_candidate_types(candidates: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in candidates:
        match = _CANDIDATE_TYPE_RE.search(line)
        key = match.group(1) if match else "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts


@dataclass(slots=True)
class StreamProfile:
    name: str
    stream_type: int
    codec_type: int
    width: int
    height: int

    @property
    def codec(self) -> str:
        return "H264" if self.codec_type == CODEC_H264 else "HEVC"

    @property
    def is_h264(self) -> bool:
        return self.codec_type == CODEC_H264

    @property
    def offer_stream_type(self) -> int:
        return _OFFER_STREAM_TYPE.get(self.stream_type, 0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "codec": self.codec,
        }


def parse_skill(skill: Any) -> dict[str, Any]:
    if isinstance(skill, dict):
        return skill
    if isinstance(skill, str) and skill:
        try:
            parsed = json.loads(skill)
        except json.JSONDecodeError as exc:
            raise EzykamProtocolError("rtc config 'skill' was not valid JSON") from exc
        if isinstance(parsed, dict):
            return parsed
    raise EzykamProtocolError("rtc config did not contain a usable 'skill'")


def list_profiles(rtc_config: Mapping[str, Any] | Any) -> list[StreamProfile]:
    skill = parse_skill(rtc_config.get("skill") if isinstance(rtc_config, dict) else None)
    videos = skill.get("videos") or []
    profiles: list[StreamProfile] = []
    for entry in videos:
        if not isinstance(entry, dict):
            continue
        stream_type = entry.get("streamType")
        if stream_type == _SKILL_STREAM_MAIN:
            name = PROFILE_MAIN
        elif stream_type == _SKILL_STREAM_SUB:
            name = PROFILE_SUB
        else:
            continue
        profiles.append(
            StreamProfile(
                name=name,
                stream_type=int(stream_type),
                codec_type=int(entry.get("codecType", CODEC_H264)),
                width=int(entry.get("width", 0)),
                height=int(entry.get("height", 0)),
            )
        )
    return profiles


def resolve_profile(
    rtc_config: Any, requested: str = PROFILE_MAIN, *, require_h264: bool = True
) -> StreamProfile:
    profiles = list_profiles(rtc_config)
    if not profiles:
        raise EzykamProtocolError("camera advertised no stream profiles")

    by_name = {p.name: p for p in profiles}
    chosen = by_name.get(requested) or by_name.get(PROFILE_MAIN) or profiles[0]

    if require_h264 and not chosen.is_h264:
        fallback = next((p for p in profiles if p.is_h264), None)
        if fallback is None:
            raise EzykamProtocolError(
                f"camera offers no H.264 stream (profiles={[p.as_dict() for p in profiles]})"
            )
        _LOGGER.warning(
            "Requested %s stream is %s (%dx%d) which cannot be decoded; falling back to %s (%dx%d)",
            chosen.name,
            chosen.codec,
            chosen.width,
            chosen.height,
            fallback.name,
            fallback.width,
            fallback.height,
        )
        chosen = fallback
    return chosen


def build_ice_servers(p2p_config: Any) -> list[Any]:
    from aiortc import RTCIceServer

    servers: list[RTCIceServer] = []
    if not isinstance(p2p_config, dict):
        return servers
    for entry in p2p_config.get("ices") or []:
        if not isinstance(entry, dict):
            continue
        urls = entry.get("urls") or entry.get("url")
        if not urls:
            continue
        servers.append(
            RTCIceServer(
                urls=urls,
                username=entry.get("username"),
                credential=entry.get("credential"),
            )
        )
    return servers


def extract_candidates(sdp: str) -> list[str]:
    out: list[str] = []
    for line in sdp.splitlines():
        line = line.strip()
        if line.startswith("a=candidate:"):
            out.append(line)
    return out


@dataclass(slots=True)
class StreamStats:
    profile: dict[str, Any] = field(default_factory=dict)
    ice_connection_state: str = "new"
    connection_state: str = "new"
    video_frames: int = 0
    audio_frames: int = 0
    last_width: int = 0
    last_height: int = 0
    last_frame_at: float = 0.0
    offer_sent_at: float = 0.0
    answer_received_at: float = 0.0
    connected_at: float = 0.0
    candidates_sent: int = 0
    candidates_received: int = 0
    local_candidates: list[str] = field(default_factory=list)
    remote_candidates: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_connected(self) -> bool:
        return self.connection_state == "connected"

    @property
    def elapsed_to_answer_ms(self) -> float:
        if not self.offer_sent_at or not self.answer_received_at:
            return 0.0
        return (self.answer_received_at - self.offer_sent_at) * 1000

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "ice_connection_state": self.ice_connection_state,
            "connection_state": self.connection_state,
            "video_frames": self.video_frames,
            "audio_frames": self.audio_frames,
            "last_width": self.last_width,
            "last_height": self.last_height,
            "answer_ms": round(self.elapsed_to_answer_ms, 1),
            "candidates_sent": self.candidates_sent,
            "candidates_received": self.candidates_received,
            "errors": list(self.errors),
        }

    def describe_ice_path(self, *, forced_relay: bool = False) -> dict[str, Any]:
        local = _count_candidate_types(self.local_candidates)
        remote = _count_candidate_types(self.remote_candidates)
        if forced_relay:
            path = "turn-relay (forced)"
        elif local.get("relay") or remote.get("relay"):
            path = "relay-available"
        elif local or remote:
            path = "direct-or-stun"
        else:
            path = "unknown"
        return {
            "path": path,
            "forced_relay": forced_relay,
            "local_candidate_types": local,
            "remote_candidate_types": remote,
        }


class SessionRouter:
    """Demultiplex inbound MQTT messages to per-camera sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, Callable[[dict[str, Any]], Awaitable[None]]] = {}

    def register(self, session_id: str, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._sessions[session_id] = handler

    def unregister(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    @property
    def session_ids(self) -> tuple[str, ...]:
        return tuple(self._sessions)

    async def dispatch(self, topic: str, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        data = payload.get("data")
        if not isinstance(data, dict):
            return
        header = data.get("header")
        if not isinstance(header, dict):
            return
        session_id = header.get("sessionid")
        handler = self._sessions.get(str(session_id)) if session_id else None
        if handler is not None:
            await handler(data)


class WebRtcSession:
    """One live WebRTC stream session for a single camera."""

    def __init__(
        self,
        *,
        client: EzykamClient,
        mqtt: EzykamMqttClient,
        router: SessionRouter,
        camera: Camera,
        profile: str = PROFILE_MAIN,
        on_video_frame: Callable[[Any], Awaitable[None] | None] | None = None,
        ice_transport_policy: str | None = None,
    ) -> None:
        self.client = client
        self.mqtt = mqtt
        self.router = router
        self.camera = camera
        self.requested_profile = profile
        self.on_video_frame = on_video_frame
        self.ice_transport_policy = ice_transport_policy

        self.session_id = new_session_id()
        self.stats = StreamStats()
        self._pc: Any = None
        self._channel: SignalingChannel | None = None
        self._resolved: StreamProfile | None = None
        self._answer_event = asyncio.Event()
        self._ended_event = asyncio.Event()
        self._end_reason: str = ""
        self._answer_sdp: str | None = None
        self._tracks: list[Any] = []
        self._tasks: list[asyncio.Task[None]] = []
        self._pending_remote: list[str] = []
        self._started = False

    @property
    def resolved_profile(self) -> StreamProfile | None:
        return self._resolved

    @property
    def end_reason(self) -> str:
        return self._end_reason

    def _mark_ended(self, reason: str) -> None:
        if not self._ended_event.is_set():
            self._end_reason = reason
            self._ended_event.set()

    async def wait_ended(self) -> str:
        await self._ended_event.wait()
        return self._end_reason

    async def start(self, *, connect_timeout: float = DEFAULT_CONNECT_TIMEOUT) -> StreamStats:
        from .compat import ensure_lenient_dtls_identity

        ensure_lenient_dtls_identity()

        from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        from aiortc.rtcconfiguration import RTCIceTransportPolicy

        rtc_config = await self.client.rtc_config(self.camera.device_id)
        if not isinstance(rtc_config, dict):
            raise EzykamProtocolError("rtc/config did not return an object")

        self._resolved = resolve_profile(rtc_config, self.requested_profile)
        self.stats.profile = self._resolved.as_dict()

        p2p = rtc_config.get("p2pConfig") or {}
        moto_id = str(p2p.get("motoId") or "")
        if not moto_id:
            raise EzykamProtocolError("rtc/config did not include p2pConfig.motoId")
        auth = p2p.get("auth") or rtc_config.get("auth")
        if not auth:
            raise EzykamProtocolError("rtc/config did not include an auth token")

        msid = self.mqtt.username.removeprefix("web_")
        self._channel = SignalingChannel(
            msid=msid,
            device_id=self.camera.device_id,
            moto_id=moto_id,
            session_id=self.session_id,
            protocol_version=str(rtc_config.get("protocolVersion") or "2.2"),
        )
        self.router.register(self.session_id, self._handle_signaling)

        config_kwargs: dict[str, Any] = {}
        if self.ice_transport_policy:
            config_kwargs["iceTransportPolicy"] = RTCIceTransportPolicy(
                self.ice_transport_policy
            )
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(
                iceServers=build_ice_servers(p2p), **config_kwargs
            )
        )
        self._pc = pc

        @pc.on("connectionstatechange")
        async def _on_conn_state() -> None:
            self.stats.connection_state = pc.connectionState
            _LOGGER.debug("pc connectionState=%s", pc.connectionState)
            if pc.connectionState in {"failed", "closed"}:
                self._mark_ended(f"connectionState={pc.connectionState}")

        @pc.on("iceconnectionstatechange")
        async def _on_ice_state() -> None:
            self.stats.ice_connection_state = pc.iceConnectionState
            _LOGGER.debug("pc iceConnectionState=%s", pc.iceConnectionState)
            if pc.iceConnectionState in {"failed", "closed"}:
                self._mark_ended(f"iceConnectionState={pc.iceConnectionState}")

        @pc.on("track")
        async def _on_track(track: Any) -> None:
            self._tracks.append(track)
            kind = getattr(track, "kind", "?")
            _LOGGER.info("Track received: %s", kind)
            if kind == "video":
                self._consume_video(track)
            else:
                self._consume_audio(track)

        pc.addTransceiver("audio", direction="sendrecv")
        pc.addTransceiver("video", direction="recvonly")

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        sdp = pc.localDescription.sdp

        await self._send_offer(sdp, auth=str(auth), p2p=p2p)
        self._send_candidates_from_sdp(sdp)

        self._started = True
        try:
            await asyncio.wait_for(self._answer_event.wait(), timeout=_ANSWER_TIMEOUT)
        except TimeoutError as exc:
            self.stats.errors.append("no answer within timeout")
            raise EzykamTransportError(
                f"No SDP answer from {self.camera.device_id} within {_ANSWER_TIMEOUT}s"
            ) from exc

        assert self._answer_sdp is not None
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=self._answer_sdp, type="answer")
        )
        await self._flush_pending_remote()
        await self._wait_connected(connect_timeout)
        return self.stats

    async def _send_offer(self, sdp: str, *, auth: str, p2p: Mapping[str, Any]) -> None:
        assert self._channel is not None
        profile = self._resolved
        assert profile is not None
        msg = {
            "sdp": sdp,
            "auth": auth,
            "mode": "webrtc",
            "datachannel_enable": profile.codec == "HEVC",
            "token": p2p.get("ices") or [],
            "stream_type": profile.offer_stream_type,
            "replay": {"is_replay": 0},
        }
        payload = self._channel.encode(PROTOCOL_SIGNALING, TYPE_OFFER, msg)
        await self.mqtt.publish(self._channel.out_topic, payload, qos=1)
        self.stats.offer_sent_at = time.monotonic()
        _LOGGER.info(
            "Offer sent for %s (%s %dx%d)",
            self.camera.device_id,
            profile.codec,
            profile.width,
            profile.height,
        )

    def _send_candidates_from_sdp(self, sdp: str) -> None:
        if self._channel is None:
            return
        self.stats.local_candidates = extract_candidates(sdp)

        async def _send_all() -> None:
            for line in self.stats.local_candidates:
                if not should_signal_candidate(line):
                    continue
                msg = {"candidate": format_outbound_candidate(line), "mode": "webrtc"}
                payload = self._channel.encode(  # type: ignore[union-attr]
                    PROTOCOL_SIGNALING, TYPE_CANDIDATE, msg
                )
                try:
                    await self.mqtt.publish(self._channel.out_topic, payload, qos=1)  # type: ignore[union-attr]
                    self.stats.candidates_sent += 1
                except EzykamTransportError:
                    return

        self._tasks.append(asyncio.create_task(_send_all()))

    async def _handle_signaling(self, data: dict[str, Any]) -> None:
        header = data.get("header") or {}
        msg = data.get("msg") or {}
        msg_type = header.get("type")

        if msg_type == TYPE_ANSWER:
            sdp = msg.get("sdp") if isinstance(msg, dict) else None
            if not isinstance(sdp, str) or not sdp:
                return
            self._answer_sdp = sdp
            self.stats.answer_received_at = time.monotonic()
            self._answer_event.set()
            return

        if msg_type == TYPE_CANDIDATE:
            raw = msg.get("candidate") if isinstance(msg, dict) else None
            if isinstance(raw, str) and raw:
                await self._add_remote_candidate(raw)
            return

        if msg_type == TYPE_DISCONNECT:
            info = msg.get("info") if isinstance(msg, dict) else None
            code = msg.get("sdk_code") if isinstance(msg, dict) else None
            if code == 12 or info == "refused":
                reason = "session overflow (refused by cloud)"
            else:
                reason = f"device disconnect code={code}"
            self.stats.errors.append(reason)
            self._mark_ended(reason)
            return

    async def _add_remote_candidate(self, raw: str) -> None:
        if self._pc is None:
            return
        self.stats.candidates_received += 1
        self.stats.remote_candidates.append(normalise_inbound_candidate(raw))
        if self._pc.remoteDescription is None:
            self._pending_remote.append(raw)
            return
        await self._apply_remote_candidate(raw)

    async def _apply_remote_candidate(self, raw: str) -> None:
        if self._pc is None:
            return
        from aiortc.sdp import candidate_from_sdp

        try:
            sdp_line = normalise_inbound_candidate(raw)
            candidate = candidate_from_sdp(sdp_line)
            candidate.sdpMid = "0"
            candidate.sdpMLineIndex = 0
            await self._pc.addIceCandidate(candidate)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("Dropping unusable remote candidate: %s", type(exc).__name__)

    async def _flush_pending_remote(self) -> None:
        pending, self._pending_remote = self._pending_remote, []
        for raw in pending:
            await self._apply_remote_candidate(raw)

    async def _wait_connected(self, timeout: float) -> None:
        assert self._pc is not None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self._pc.connectionState
            if state == "connected":
                self.stats.connected_at = time.monotonic()
                self.stats.connection_state = state
                return
            if state == "failed":
                raise EzykamTransportError(
                    f"WebRTC connection to {self.camera.device_id} failed"
                )
            await asyncio.sleep(0.1)
        raise EzykamTransportError(
            f"WebRTC did not connect within {timeout:.0f}s "
            f"(state={self._pc.connectionState}, ice={self._pc.iceConnectionState})"
        )

    def _consume_video(self, track: Any) -> None:
        async def _run() -> None:
            try:
                while True:
                    frame = await track.recv()
                    self.stats.video_frames += 1
                    self.stats.last_width = frame.width
                    self.stats.last_height = frame.height
                    self.stats.last_frame_at = time.monotonic()
                    if self.on_video_frame is not None:
                        result = self.on_video_frame(frame)
                        if asyncio.iscoroutine(result):
                            await result
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                msg = f"video track ended: {type(exc).__name__}: {exc}"
                self.stats.errors.append(msg)
                self._mark_ended(msg)

        self._tasks.append(asyncio.create_task(_run()))

    def _consume_audio(self, track: Any) -> None:
        async def _run() -> None:
            try:
                while True:
                    await track.recv()
                    self.stats.audio_frames += 1
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                return

        self._tasks.append(asyncio.create_task(_run()))

    async def stop(self) -> None:
        if self._channel is not None:
            self.router.unregister(self.session_id)
            try:
                msg = {"type": "disconnect", "reason": 4}
                payload = self._channel.encode(PROTOCOL_SIGNALING, TYPE_DISCONNECT, msg)
                await self.mqtt.publish(self._channel.out_topic, payload, qos=1)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Failed to publish WebRTC disconnect: %s", exc)
            self._channel = None

        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("WebRTC task exited with error during stop: %s", exc)
        self._tasks.clear()

        pc = self._pc
        self._pc = None
        if pc is not None:
            try:
                await pc.close()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Failed to close peer connection: %s", exc)
        self._started = False
        self._mark_ended("stopped")
