"""Phase 1 camera supervisor: EzyKam+ Cloud -> WebRTC -> Recorder & AI Pipeline."""

from __future__ import annotations

import asyncio
import html
import logging
import time
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Any

from ..ai import (
    GeminiVisionVerifier,
    LearnedFeedbackStore,
    MotionDetector,
    ObjectDetector,
    SurveillancePipeline,
    SuspectAlert,
    create_detector,
    encode_jpeg,
)
from ..config import AppConfig
from ..ezykam import (
    AuthSession,
    Camera,
    EzykamClient,
    EzykamError,
    EzykamMqttClient,
    EzykamTransportError,
    QrChallenge,
    QrLoginFlow,
    SessionExpiredError,
    SessionRouter,
    WebRtcSession,
    discover_with_retry,
    extract_broker_host,
    load_session,
    save_session,
    user_topic,
)
from ..ezykam.const import SESSION_LIFETIME_DAYS, SESSION_WARN_AGE_HOURS
from ..notifier import TelegramNotifier
from ..recorder import StorageManager, VideoRecorder
from .base import CameraRuntimeStatus
from .checkpoints import CameraPatrolProfile, detection_in_roi, load_checkpoint_profiles
from .patrol import PtzPatrolController

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _ManagedCamera:
    camera: Camera
    recorder: VideoRecorder
    pipeline: SurveillancePipeline
    patrol: PtzPatrolController | None = None
    session: WebRtcSession | None = None
    last_error: str = ""
    task: asyncio.Task[None] | None = None


class EzykamCloudSource:
    """Supervises QR login, camera discovery, WebRTC streaming, AI, and recording."""

    def __init__(
        self,
        *,
        config: AppConfig,
        notifier: TelegramNotifier,
    ) -> None:
        self.config = config
        self.notifier = notifier
        self._client: EzykamClient | None = None
        self._mqtt: EzykamMqttClient | None = None
        self._router = SessionRouter()
        self._cameras: dict[str, _ManagedCamera] = {}
        self._detector: ObjectDetector | None = None
        self._vision: GeminiVisionVerifier | None = None
        self._checkpoint_profiles: dict[str, CameraPatrolProfile] = load_checkpoint_profiles(
            config.checkpoints_path
        )
        self._storage = StorageManager(
            directories=[config.recordings_dir, config.alerts_dir, config.snapshots_dir],
            max_storage_gb=config.max_storage_gb,
            retention_days=config.retention_days,
        )
        self.feedback = LearnedFeedbackStore(
            zones_path=config.learned_zones_path,
            dataset_dir=config.feedback_dataset_dir,
        )

        self._stop = asyncio.Event()
        self._wake_supervisor = asyncio.Event()
        self._login_lock = asyncio.Lock()
        self._expiry_lock = asyncio.Lock()
        self._mqtt_lock = asyncio.Lock()
        self._consecutive_signaling_timeouts: int = 0
        self._last_forced_refresh_at: float = 0.0
        self._active_login_flow: QrLoginFlow | None = None
        self._expiry_warned_sid: str = ""
        self._expired_notified_sid: str = ""
        self._supervisor_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[None]] = set()

    def _spawn_task(self, coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[None]:
        task = asyncio.create_task(coro, name=name)
        self._bg_tasks.add(task)

        def _on_done(done: asyncio.Task[None]) -> None:
            self._bg_tasks.discard(done)
            if done.cancelled():
                return
            exc = done.exception()
            if exc is not None:
                _LOGGER.warning("Background task %s failed: %s", done.get_name(), exc)

        task.add_done_callback(_on_done)
        return task

    def request_qr_login_if_unauthenticated(self, *, chat_id: str | None = None) -> None:
        if self._client is not None and not self._client.is_authenticated:
            self._spawn_task(self.trigger_qr_login(chat_id=chat_id), name="ezykam-paired-qr")

    async def start(self) -> None:
        self._stop.clear()
        self._detector = create_detector(
            backend=self.config.ai_backend,
            model_path=self.config.ai_model,
            confidence=self.config.ai_confidence,
            target_classes=self.config.ai_target_classes,
            motion_sensitivity=self.config.ai_motion_sensitivity,
            motion_min_area_ratio=self.config.ai_motion_min_area_ratio,
        )
        if self.config.gemini_api_key:
            self._vision = GeminiVisionVerifier(
                api_key=self.config.gemini_api_key,
                model=self.config.gemini_model,
            )

        saved_auth = load_session(self.config.session_path)
        self._client = EzykamClient(
            auth=saved_auth or AuthSession(region=self.config.ezykam_region),
            base_url=self.config.ezykam_base_url,
            region=self.config.ezykam_region,
        )

        if not self._client.is_authenticated:
            if self.notifier.is_configured:
                _LOGGER.warning("No valid EzyKam+ session found; scheduling QR login")
                await self.notifier.send_message(
                    "🔐 <b>Ai-Cam started without an EzyKam+ login.</b>\n"
                    "Sending a QR code now — open <b>ezyKam+</b> → <b>Scan</b> to connect."
                )
                self._spawn_task(
                    self.trigger_qr_login(chat_id=self.notifier.default_chat_id),
                    name="ezykam-initial-qr",
                )
            else:
                _LOGGER.info(
                    "Waiting for first /start message on Telegram bot to pair chat ID and send QR code"
                )
        else:
            _LOGGER.info("Loaded saved EzyKam+ session (%s)", self._client.auth.sid_fingerprint)

        self._supervisor_task = asyncio.create_task(
            self._supervisor_loop(), name="ezykam-supervisor"
        )
        self._cleanup_task = asyncio.create_task(
            self._cleanup_loop(), name="storage-cleanup"
        )

    async def stop(self) -> None:
        self._stop.set()
        self._wake_supervisor.set()
        if self._active_login_flow is not None:
            self._active_login_flow.cancel()

        for task in (self._supervisor_task, self._cleanup_task, *list(self._bg_tasks)):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._bg_tasks.clear()

        await self._stop_all_cameras()

        if self._mqtt is not None:
            await self._mqtt.stop()
            self._mqtt = None
        if self._vision is not None:
            await self._vision.close()
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def trigger_qr_login(self, *, chat_id: str | None = None) -> bool:
        """Mint a QR code, send it to Telegram (and save local PNG), and wait for scan."""
        if self._client is None:
            return False
        if self._login_lock.locked():
            await self.notifier.send_message(
                "⏳ A QR login is already waiting for your scan.", chat_id=chat_id
            )
            return False

        async with self._login_lock:
            flow = QrLoginFlow(self._client)
            self._active_login_flow = flow
            try:
                challenge: QrChallenge = await flow.start()
                if challenge.image_png:
                    qr_path = self.config.data_dir / "session" / "login_qr.png"
                    qr_path.parent.mkdir(parents=True, exist_ok=True)
                    qr_path.write_bytes(challenge.image_png)
                    _LOGGER.info("Saved login QR code to %s", qr_path)
                    await self.notifier.send_photo(
                        challenge.image_png,
                        caption=(
                            "📱 <b>Scan this QR code in ezyKam+ app</b>\n"
                            "Open <b>ezyKam+</b> → <b>+ / Scan</b> within 5 minutes.\n"
                            "<i>(Session stays active for ~3 days.)</i>"
                        ),
                        filename="ezykam_login_qr.png",
                        chat_id=chat_id,
                    )
                else:
                    await self.notifier.send_message(
                        "QR token created, but PNG image could not be fetched. Try /login again.",
                        chat_id=chat_id,
                    )

                session = await flow.wait_for_approval()
                save_session(self.config.session_path, session)
                self._expiry_warned_sid = ""
                self._expired_notified_sid = ""
                self._wake_supervisor.set()
                await self.notifier.send_message(
                    "✅ <b>EzyKam+ login successful!</b> Discovering cameras now...",
                    chat_id=chat_id,
                )
                return True
            except EzykamError as exc:
                _LOGGER.warning("QR login did not complete: %s", exc)
                await self.notifier.send_message(
                    f"❌ QR login did not complete: {html.escape(str(exc))}\n"
                    "Send /login whenever you are ready to scan.",
                    chat_id=chat_id,
                )
                return False
            finally:
                self._active_login_flow = None

    async def _sleep_or_wake(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._wake_supervisor.wait(), timeout=seconds)
        except TimeoutError:
            pass
        finally:
            self._wake_supervisor.clear()

    async def _supervisor_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self._client is None or not self._client.is_authenticated:
                    await self._sleep_or_wake(5.0)
                    continue

                self._check_session_age_warning()
                inventory = await discover_with_retry(self._client)
                selected = self._select_cameras(inventory.cameras)

                if not selected:
                    _LOGGER.warning(
                        "No matching online cameras found (total discovered=%d)",
                        inventory.camera_count,
                    )
                    await self._sleep_or_wake(30.0)
                    continue

                await self._ensure_mqtt()
                await self._reconcile_cameras(selected)
                await self._sleep_or_wake(90.0)

            except SessionExpiredError:
                await self._handle_session_expired()
                await self._sleep_or_wake(15.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Supervisor error: %s", exc)
                await self._sleep_or_wake(15.0)

    def _check_session_age_warning(self) -> None:
        if self._client is None or not self._client.is_authenticated:
            return
        auth = self._client.auth
        if auth.age_hours >= SESSION_WARN_AGE_HOURS and self._expiry_warned_sid != auth.sid_fingerprint:
            self._expiry_warned_sid = auth.sid_fingerprint
            remaining_h = max(0.0, SESSION_LIFETIME_DAYS * 24.0 - auth.age_hours)
            self._spawn_task(
                self.notifier.send_message(
                    f"⚠️ <b>EzyKam+ session expires soon</b> (~{remaining_h:.0f}h left).\n"
                    "Send /login whenever convenient to scan a fresh QR code.",
                    broadcast=True,
                ),
                name="ezykam-expiry-warn",
            )

    async def _handle_session_expired(self) -> None:
        if self._client is None:
            return
        async with self._expiry_lock:
            if self._client is None:
                return
            sid_fp = self._client.auth.sid_fingerprint
            if self._expired_notified_sid == sid_fp:
                return
            self._expired_notified_sid = sid_fp
            _LOGGER.warning("EzyKam+ session expired (%s)", sid_fp)
            await self._stop_all_cameras()
            if self._mqtt is not None:
                await self._mqtt.stop()
                self._mqtt = None
            self._consecutive_signaling_timeouts = 0

            await self.notifier.send_message(
                "🔴 <b>EzyKam+ web session expired (3-day cloud limit).</b>\n"
                "Sending a fresh QR code — scan it with <b>ezyKam+</b> to resume monitoring.",
                broadcast=True,
            )
            self._spawn_task(
                self.trigger_qr_login(chat_id=self.config.telegram_chat_id),
                name="ezykam-reauth-qr",
            )

    def _select_cameras(self, cameras: list[Camera]) -> list[Camera]:
        if self.config.ezykam_camera_ids:
            if len(self.config.ezykam_camera_ids) == 1 and self.config.ezykam_camera_ids[0].lower() == "all":
                return [c for c in cameras if c.online] or cameras[:1]
            wanted = set(self.config.ezykam_camera_ids)
            return [c for c in cameras if c.device_id in wanted]
        if self.config.ezykam_camera_name:
            needle = self.config.ezykam_camera_name.lower()
            return [c for c in cameras if needle in c.name.lower()]
        online = [c for c in cameras if c.online]
        return online[:1] if online else cameras[:1]

    async def _ensure_mqtt(self, *, force_refresh: bool = False) -> EzykamMqttClient:
        assert self._client is not None
        async with self._mqtt_lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._mqtt is not None
                and self._mqtt.is_connected
            ):
                return self._mqtt
            if (
                force_refresh
                and self._mqtt is not None
                and self._mqtt.is_connected
                and self._last_forced_refresh_at > 0
                and (now - self._last_forced_refresh_at) < 30.0
            ):
                return self._mqtt

            old_mqtt = self._mqtt
            self._mqtt = None
            if old_mqtt is not None:
                await old_mqtt.stop()

            creds = await self._client.get_msid()
            if not isinstance(creds, dict) or not creds.get("msid"):
                raise RuntimeError("getMsid returned invalid credentials")
            msid = str(creds["msid"])
            password = str(creds.get("password") or "")
            host = extract_broker_host(self._client.auth.mqtt_url_cpplus)

            mqtt = EzykamMqttClient(
                host=host,
                msid=msid,
                password=password,
                on_message=self._router.dispatch,
            )
            mqtt.subscribe(user_topic(msid), qos=1)
            await mqtt.start()
            try:
                await mqtt.wait_connected(timeout=25.0)
            except Exception:
                await mqtt.stop()
                raise
            self._mqtt = mqtt
            if force_refresh:
                self._last_forced_refresh_at = time.monotonic()
            self._consecutive_signaling_timeouts = 0
            return mqtt

    async def _reconcile_cameras(self, cameras: list[Camera]) -> None:
        desired_ids = {c.device_id for c in cameras}
        for dev_id in list(self._cameras):
            if dev_id not in desired_ids:
                await self._stop_camera(dev_id)

        for cam in cameras:
            managed = self._cameras.get(cam.device_id)
            if managed is None:
                self._start_camera(cam)
            else:
                managed.camera = cam

    def _start_camera(self, camera: Camera) -> None:
        assert self._detector is not None
        assert self._client is not None
        recorder = VideoRecorder(
            camera_id=camera.device_id,
            camera_name=camera.name or camera.device_id,
            recordings_dir=self.config.recordings_dir,
            alerts_dir=self.config.alerts_dir,
            timezone=self.config.tzinfo,
            mode=self.config.recording_mode,
            schedule_spec=self.config.recording_schedule,
            segment_seconds=self.config.recording_segment_seconds,
            fps=self.config.recording_fps,
            pre_seconds=self.config.alert_clip_pre_seconds,
        )
        recorder.start()

        pipeline = SurveillancePipeline(
            camera_id=camera.device_id,
            camera_name=camera.name or camera.device_id,
            detector=self._detector,
            motion_detector=MotionDetector(
                sensitivity=self.config.ai_motion_sensitivity,
                min_area_ratio=self.config.ai_motion_min_area_ratio,
            ),
            timezone=self.config.tzinfo,
            schedule_spec=self.config.ai_schedule,
            enabled=self.config.ai_enabled,
            check_interval_seconds=self.config.ai_check_interval_seconds,
            heartbeat_seconds=self.config.ai_heartbeat_seconds,
            confirm_frames=self.config.ai_confirm_frames,
            confirm_window_seconds=self.config.ai_confirm_window_seconds,
            cooldown_seconds=self.config.alert_cooldown_seconds,
            static_confidence=self.config.ai_static_confidence,
            stationary_suppress_seconds=self.config.ai_stationary_suppress_seconds,
            min_person_height_ratio=self.config.ai_min_person_height_ratio,
            min_person_area_ratio=self.config.ai_min_person_area_ratio,
            vision_verifier=self._vision,
            vision_gate_alerts=self.config.gemini_gate_alerts,
            feedback_store=self.feedback,
            on_alert=self._on_suspect_alert,
        )

        profile = self._checkpoint_profiles.get(camera.device_id)
        patrol_enabled = (
            self.config.patrol_enabled and profile.patrol_enabled
            if profile is not None
            else self.config.patrol_enabled
        )
        patrol_schedule = (
            profile.schedule or self.config.patrol_schedule
            if profile is not None
            else self.config.patrol_schedule
        )
        checkpoints = profile.checkpoints if profile is not None else None

        patrol = PtzPatrolController(
            client=self._client,
            device_id=camera.device_id,
            camera_name=camera.name or camera.device_id,
            timezone=self.config.tzinfo,
            enabled=patrol_enabled,
            schedule_spec=patrol_schedule,
            dwell_seconds=self.config.patrol_dwell_seconds,
            step_seconds=self.config.patrol_step_seconds,
            stops=self.config.patrol_stops,
            checkpoints=checkpoints,
            on_before_move=pipeline.suppress_for_ptz,
            get_latest_frame=recorder.get_latest_frame,
        )
        pipeline.get_view_key = (
            lambda p=patrol: p.current_checkpoint.name if p.current_checkpoint is not None else ""
        )
        patrol.start()

        managed = _ManagedCamera(
            camera=camera, recorder=recorder, pipeline=pipeline, patrol=patrol
        )
        managed.task = asyncio.create_task(
            self._camera_stream_loop(managed), name=f"cam-{camera.device_id[-6:]}"
        )
        self._cameras[camera.device_id] = managed

    async def _stop_camera(self, device_id: str) -> None:
        managed = self._cameras.pop(device_id, None)
        if managed is None:
            return
        if managed.patrol is not None:
            await managed.patrol.stop()
        if managed.task is not None:
            managed.task.cancel()
            try:
                await managed.task
            except asyncio.CancelledError:
                pass
        if managed.session is not None:
            await managed.session.stop()
        managed.recorder.stop()

    async def _stop_all_cameras(self) -> None:
        for dev_id in list(self._cameras):
            await self._stop_camera(dev_id)

    async def _camera_stream_loop(self, managed: _ManagedCamera) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            if not managed.camera.online:
                managed.last_error = "Camera offline in EzyKam+ cloud"
                await asyncio.sleep(20)
                continue

            if self._client is None:
                await asyncio.sleep(3)
                continue

            session: WebRtcSession | None = None
            mqtt_used: EzykamMqttClient | None = None
            try:
                mqtt_used = await self._ensure_mqtt()

                async def _on_frame(av_frame: Any) -> None:
                    bgr = await asyncio.to_thread(av_frame.to_ndarray, format="bgr24")
                    managed.recorder.push_frame(bgr)
                    await managed.pipeline.process_frame(bgr)

                session = WebRtcSession(
                    client=self._client,
                    mqtt=mqtt_used,
                    router=self._router,
                    camera=managed.camera,
                    profile=self.config.ezykam_stream_profile,
                    on_video_frame=_on_frame,
                    ice_transport_policy=self.config.ezykam_ice_policy,
                )
                managed.session = session
                await session.start(connect_timeout=35.0)
                managed.last_error = ""
                backoff = 2.0
                self._consecutive_signaling_timeouts = 0
                _LOGGER.info("Live stream connected for %s", managed.camera.name)

                # Monitor for stream drop OR stale video frames (>45s without frame)
                while not self._stop.is_set():
                    if session._ended_event.is_set():
                        raise RuntimeError(f"WebRTC ended: {session.end_reason}")
                    if (
                        session.stats.last_frame_at > 0
                        and time.monotonic() - session.stats.last_frame_at > 45.0
                    ):
                        raise RuntimeError("No video frames received for 45s")
                    await asyncio.sleep(2.0)

            except SessionExpiredError:
                managed.last_error = "Session expired"
                self._spawn_task(self._handle_session_expired(), name="ezykam-session-expired")
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                managed.last_error = str(exc)
                signaling_stalled = isinstance(exc, EzykamTransportError) and (
                    "No SDP answer" in str(exc) or "MQTT is not connected" in str(exc)
                )
                if signaling_stalled:
                    if mqtt_used is not None and self._mqtt is not mqtt_used:
                        _LOGGER.info(
                            "Stream %s timed out on stale MQTT session; retrying on refreshed session",
                            managed.camera.name,
                        )
                        backoff = 2.0
                        await asyncio.sleep(backoff)
                        continue
                    self._consecutive_signaling_timeouts += 1
                    if self._consecutive_signaling_timeouts >= 2:
                        _LOGGER.warning(
                            "Refreshing EzyKam+ MQTT signaling session after %d consecutive timeouts (%s)",
                            self._consecutive_signaling_timeouts,
                            managed.camera.name,
                        )
                        try:
                            await self._ensure_mqtt(force_refresh=True)
                        except SessionExpiredError:
                            managed.last_error = "Session expired"
                            self._spawn_task(
                                self._handle_session_expired(),
                                name="ezykam-session-expired",
                            )
                            return
                        except Exception as refresh_exc:  # noqa: BLE001
                            _LOGGER.warning("MQTT refresh failed: %s", refresh_exc)
                        else:
                            backoff = 2.0
                            await asyncio.sleep(backoff)
                            continue
                _LOGGER.warning(
                    "Stream loop error for %s (%s); reconnecting in %.0fs",
                    managed.camera.name,
                    exc,
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 60.0)
            finally:
                if session is not None:
                    await session.stop()
                    managed.session = None

    @staticmethod
    def _feedback_markup(alert_id: str, *, verdict: str = "") -> dict[str, Any]:
        if verdict == "false":
            return {
                "inline_keyboard": [
                    [{"text": "🚫 Muted False Alarm (Undo)", "callback_data": f"fb:undo:{alert_id}"}]
                ]
            }
        if verdict == "real":
            return {
                "inline_keyboard": [
                    [{"text": "✅ Verified Real Human (Undo)", "callback_data": f"fb:undo:{alert_id}"}]
                ]
            }
        return {
            "inline_keyboard": [
                [
                    {"text": "❌ False Alarm (Learn)", "callback_data": f"fb:false:{alert_id}"},
                    {"text": "✅ Real Human", "callback_data": f"fb:real:{alert_id}"},
                ]
            ]
        }

    async def handle_feedback_callback(
        self, _chat_id: str, _message_id: int | None, data: str
    ) -> tuple[str | None, dict[str, Any] | None]:
        parts = data.split(":", 2)
        if len(parts) != 3 or parts[0] != "fb":
            return "Invalid feedback", None
        action, alert_id = parts[1], parts[2]
        if action not in {"false", "real", "undo"}:
            return "Unknown feedback action", None

        outcome = await asyncio.to_thread(self.feedback.apply_feedback, alert_id, action)
        if outcome is None:
            return "Alert record expired — use /ignore to mute the latest spot.", {"inline_keyboard": []}

        if action == "false":
            for m in self._cameras.values():
                m.pipeline._hits.clear()
            return (
                f"Learned false alarm on {outcome.camera_name} ({outcome.total_zones} active zone(s))",
                self._feedback_markup(alert_id, verdict="false"),
            )
        if action == "real":
            return (
                f"Saved verified human sample ({outcome.camera_name})",
                self._feedback_markup(alert_id, verdict="real"),
            )
        return (
            "Feedback undone",
            self._feedback_markup(alert_id, verdict=""),
        )

    async def _on_suspect_alert(self, alert: SuspectAlert) -> None:
        top_conf = max((d.confidence for d in alert.detections), default=0.0)
        labels = ", ".join(sorted({d.label for d in alert.detections}))
        ts_str = alert.timestamp.strftime("%d %b %Y, %I:%M:%S %p %Z")
        managed = self._cameras.get(alert.camera_id)
        cp = (
            managed.patrol.current_checkpoint
            if (managed is not None and managed.patrol is not None)
            else None
        )
        view_key = cp.name if cp is not None else ""
        zone_line = ""
        if cp is not None:
            breach = False
            if cp.roi_box is not None and managed is not None:
                stats = managed.session.stats if managed.session is not None else None
                shape: tuple[int, int] | None = None
                if stats is not None and stats.last_width > 0 and stats.last_height > 0:
                    shape = (stats.last_height, stats.last_width)
                else:
                    latest = managed.recorder.get_latest_frame()
                    if latest is not None:
                        h, w = latest[0].shape[:2]
                        shape = (h, w)
                if shape is not None:
                    breach = any(
                        detection_in_roi(d.bbox, shape, cp.roi_box)
                        for d in alert.detections
                    )
            tag = " ⚠️ <b>[ENTRY ZONE BREACH]</b>" if breach else ""
            zone_line = f"\n📍 Zone: <b>{html.escape(cp.name)}</b>{tag}"

        alert_id = await asyncio.to_thread(
            self.feedback.record_pending_alert,
            camera_id=alert.camera_id,
            camera_name=alert.camera_name,
            view_key=view_key,
            raw_jpeg=alert.raw_jpeg,
            frame_shape=alert.frame_shape,
            detections=alert.detections,
            timestamp=alert.timestamp,
        )

        caption = (
            f"🚨 <b>SUSPECT ALERT — {html.escape(alert.camera_name)}</b>"
            f"{zone_line}\n"
            f"🕒 {html.escape(ts_str)}\n"
            f"🎯 Detected: <b>{html.escape(labels)}</b> ({top_conf:.0%})"
        )
        if alert.vision_verdict is not None:
            caption += f"\n🤖 AI Note: {html.escape(alert.vision_verdict.summary)}"

        # 1. Send photo immediately for lowest latency
        await self.notifier.send_photo(
            alert.annotated_jpeg,
            caption=caption,
            filename=f"alert_{alert.timestamp.strftime('%Y%m%d_%H%M%S')}.jpg",
            broadcast=True,
            reply_markup=self._feedback_markup(alert_id),
        )

        # 2. If Gemini is enabled in non-gating mode, enrich with AI description asynchronously
        if self._vision is not None and not self.config.gemini_gate_alerts:
            self._spawn_task(
                self._send_vision_followup(alert, view_key=view_key),
                name="ezykam-vision-followup",
            )

        # 3. Pause patrol so camera keeps watching the suspect + export pre/post clip
        if managed is not None:
            if managed.patrol is not None:
                managed.patrol.notify_suspect_seen(self.config.alert_cooldown_seconds)
            self._spawn_task(self._send_alert_clip(managed, alert), name="ezykam-alert-clip")

    async def _send_vision_followup(
        self, alert: SuspectAlert, *, view_key: str = ""
    ) -> None:
        if self._vision is None:
            return
        try:
            verdict = await self._vision.analyze(alert.raw_jpeg)
            await asyncio.to_thread(
                self.feedback.record_gemini_verdict,
                camera_id=alert.camera_id,
                camera_name=alert.camera_name,
                view_key=view_key,
                raw_jpeg=alert.raw_jpeg,
                frame_shape=alert.frame_shape,
                detections=alert.detections,
                person_visible=verdict.person_visible,
                summary=verdict.summary,
            )
            icon = "⚠️" if verdict.suspicious else "ℹ️"
            await self.notifier.send_message(
                f"{icon} <b>AI Image Check ({html.escape(alert.camera_name)}):</b>\n"
                f"{html.escape(verdict.summary)}",
                broadcast=True,
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Failed to send vision follow-up: %s", exc)

    async def _send_alert_clip(self, managed: _ManagedCamera, alert: SuspectAlert) -> None:
        try:
            clip_path = await managed.recorder.capture_clip(
                post_seconds=self.config.alert_clip_post_seconds,
                label="suspect",
            )
            await self.notifier.send_video(
                clip_path,
                caption=f"🎥 <b>Clip:</b> {html.escape(alert.camera_name)} ({alert.timestamp.strftime('%I:%M:%S %p')})",
                broadcast=True,
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Failed to export/send alert clip: %s", exc)

    async def _cleanup_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._storage.cleanup)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Cleanup failed: %s", exc)
            await asyncio.sleep(1800)

    # ------------------------------------------------------------------
    # Control hooks for Telegram commands
    # ------------------------------------------------------------------
    def set_ai_enabled(self, enabled: bool) -> None:
        self.config.ai_enabled = enabled
        for managed in self._cameras.values():
            managed.pipeline.enabled = enabled

    def set_recording_mode(self, mode: str) -> None:
        self.config.recording_mode = mode
        for managed in self._cameras.values():
            managed.recorder.mode = mode

    def set_patrol_enabled(self, enabled: bool) -> None:
        self.config.patrol_enabled = enabled
        for managed in self._cameras.values():
            if managed.patrol is not None:
                managed.patrol.set_enabled(enabled)

    def ignore_last_alert(self, *, ttl_seconds: float = 21600.0) -> int:
        candidates = [
            m.pipeline for m in self._cameras.values() if m.pipeline._last_alert_context is not None
        ]
        if not candidates:
            return 0
        latest = max(candidates, key=lambda p: p._last_alert_at)
        return latest.ignore_last_alert(ttl_seconds=ttl_seconds)

    def clear_ignored_zones(self) -> int:
        cleared = sum(m.pipeline.clear_ignored_zones() for m in self._cameras.values())
        cleared += self.feedback.clear_zones()
        return cleared

    async def move_camera(self, direction: str, duration: float = 1.0) -> list[str]:
        if self._client is None:
            return []
        moved: list[str] = []
        for managed in self._cameras.values():
            managed.pipeline.suppress_for_ptz(duration + 1.5)
            await self._client.ptz_nudge(
                managed.camera.device_id, direction, duration_seconds=duration
            )
            moved.append(managed.camera.name or managed.camera.device_id)
        return moved

    async def send_snapshot(self, chat_id: str) -> bool:
        sent_any = False
        for managed in self._cameras.values():
            latest = managed.recorder.get_latest_frame()
            if latest is None:
                continue
            frame_bgr, captured_at = latest
            jpeg = await asyncio.to_thread(encode_jpeg, frame_bgr)
            ts = captured_at.strftime("%d %b %Y, %I:%M:%S %p %Z")
            ok = await self.notifier.send_photo(
                jpeg,
                caption=f"📸 <b>{html.escape(managed.camera.name)}</b>\n🕒 {html.escape(ts)}",
                chat_id=chat_id,
            )
            sent_any = sent_any or ok
        return sent_any

    async def send_live_clip(self, chat_id: str) -> bool:
        sent_any = False
        for managed in self._cameras.values():
            if managed.recorder.get_latest_frame() is None:
                continue
            clip_path = await managed.recorder.capture_clip(
                post_seconds=max(5, self.config.alert_clip_post_seconds),
                label="manual",
            )
            ok = await self.notifier.send_video(
                clip_path,
                caption=f"🎬 <b>Live Clip:</b> {html.escape(managed.camera.name)}",
                chat_id=chat_id,
            )
            sent_any = sent_any or ok
        return sent_any

    def statuses(self) -> list[CameraRuntimeStatus]:
        out: list[CameraRuntimeStatus] = []
        for managed in self._cameras.values():
            sess = managed.session
            stats = sess.stats if sess is not None else None
            cp_name = (
                managed.patrol.current_checkpoint.name
                if (managed.patrol is not None and managed.patrol.current_checkpoint is not None)
                else ""
            )
            out.append(
                CameraRuntimeStatus(
                    camera_id=managed.camera.device_id,
                    camera_name=managed.camera.name or managed.camera.device_id,
                    online=managed.camera.online,
                    streaming=bool(stats and stats.is_connected),
                    width=stats.last_width if stats else 0,
                    height=stats.last_height if stats else 0,
                    frames_received=stats.video_frames if stats else 0,
                    recording_active=managed.recorder.is_recording_active,
                    recording_mode=managed.recorder.mode,
                    ai_armed=managed.pipeline.is_armed(),
                    ai_backend=getattr(managed.pipeline.detector, "name", "ai"),
                    total_alerts=managed.pipeline.total_alerts,
                    patrol_active=bool(managed.patrol and managed.patrol.is_scheduled_now()),
                    patrol_moves=managed.patrol.moves_completed if managed.patrol else 0,
                    current_checkpoint=cp_name,
                    last_error=managed.last_error,
                )
            )
        return out

    def format_patrol_text(self) -> str:
        state = "ON" if self.config.patrol_enabled else "OFF"
        lines = [
            f"🔄 <b>Smart Entry-Point Patrol: {state}</b>",
            f"• Schedule: <code>{self.config.patrol_schedule}</code>",
        ]
        if self._checkpoint_profiles:
            for profile in self._checkpoint_profiles.values():
                name = html.escape(profile.camera_name or profile.device_id)
                if not profile.checkpoints:
                    lines.append(f"\n📷 <b>{name}</b>: No checkpoints (standby)")
                    continue
                if len(profile.checkpoints) == 1:
                    cp = profile.checkpoints[0]
                    lines.append(
                        f"\n📷 <b>{name}</b>: Fixed point — <b>{html.escape(cp.name)}</b> (0 wear)"
                    )
                    continue
                lines.append(f"\n📷 <b>{name}</b> ({len(profile.checkpoints)} checkpoints):")
                for idx, cp in enumerate(profile.checkpoints, start=1):
                    lines.append(
                        f"  {idx}. <b>{html.escape(cp.name)}</b> — {cp.dwell_seconds:.0f}s ({cp.risk_level})"
                    )
        else:
            lines.append(
                f"• Generic Sweep: {self.config.patrol_dwell_seconds:.0f}s dwell across {self.config.patrol_stops} stops"
            )
        lines.append("\nUsage: <code>/patrol on</code> or <code>/patrol off</code>")
        return "\n".join(lines)

    def format_status_text(self) -> str:
        storage = self._storage.stats()
        auth_line = "Not logged in"
        if self._client is not None and self._client.is_authenticated:
            age_h = self._client.auth.age_hours
            left_h = max(0.0, SESSION_LIFETIME_DAYS * 24.0 - age_h)
            auth_line = f"Active ({age_h:.1f}h old, ~{left_h:.0f}h left)"

        fb = self.feedback.stats()
        lines = [
            "🛡️ <b>Ai-Cam Status (Phase 1 Cloud)</b>",
            f"🔑 Session: {auth_line}",
            f"💾 Storage: {storage.total_gb:.2f} / {self.config.max_storage_gb:.0f} GB ({storage.file_count} files)",
            f"🧠 Learned: {fb['zones']} muted zone(s) | Dataset: {fb['real_samples']} real, {fb['false_samples']} false",
        ]
        cams = self.statuses()
        if not cams:
            lines.append("📷 Cameras: Waiting for discovery / login")
        for cam in cams:
            stream_state = (
                f"Live ({cam.width}x{cam.height}, {cam.frames_received} frames)"
                if cam.streaming
                else f"Reconnecting ({cam.last_error or 'starting'})"
            )
            profile = self._checkpoint_profiles.get(cam.camera_id)
            if profile is not None and len(profile.checkpoints) == 1:
                patrol_line = (
                    f"• Guard Zone: Fixed — {html.escape(profile.checkpoints[0].name)} (0 motor moves)"
                )
            elif profile is not None and len(profile.checkpoints) >= 2:
                zone = cam.current_checkpoint or profile.checkpoints[0].name
                patrol_line = (
                    f"• Guard Patrol: {'Active' if cam.patrol_active else 'Off'} "
                    f"({len(profile.checkpoints)} zones | Now: {html.escape(zone)} | Moves: {cam.patrol_moves})"
                )
            else:
                patrol_line = (
                    f"• Auto-Rotate Patrol: {'Active' if cam.patrol_active else 'Off'} "
                    f"(Moves: {cam.patrol_moves}, Dwell: {self.config.patrol_dwell_seconds:.0f}s)"
                )
            lines.extend(
                [
                    "",
                    f"📷 <b>{html.escape(cam.camera_name)}</b> ({'Online' if cam.online else 'Offline'})",
                    f"• Stream: {html.escape(stream_state)}",
                    f"• Recording: {cam.recording_mode} ({'Writing' if cam.recording_active else 'Standby'})",
                    f"• AI Suspect Watch: {'Armed' if cam.ai_armed else 'Paused'} [{cam.ai_backend}] (Alerts: {cam.total_alerts})",
                    patrol_line,
                ]
            )
        return "\n".join(lines)
