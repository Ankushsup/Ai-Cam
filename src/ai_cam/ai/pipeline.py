"""Motion-gated AI suspect detection pipeline with confirmation & cooldown."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from ..recorder.schedule import is_in_schedule
from .detector import Detection, ObjectDetector, annotate_detections, encode_jpeg
from .motion import MotionDetector
from .vision import GeminiVisionVerifier, VisionVerdict

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class SuspectAlert:
    camera_id: str
    camera_name: str
    timestamp: datetime
    detections: list[Detection]
    annotated_jpeg: bytes
    raw_jpeg: bytes
    motion_ratio: float
    detector_backend: str
    vision_verdict: VisionVerdict | None = None


AlertCallback = Callable[[SuspectAlert], Awaitable[None]]


class SurveillancePipeline:
    """Evaluates decoded video frames and emits confirmed SuspectAlerts."""

    def __init__(
        self,
        *,
        camera_id: str,
        camera_name: str,
        detector: ObjectDetector,
        motion_detector: MotionDetector,
        timezone: ZoneInfo,
        schedule_spec: str = "24x7",
        enabled: bool = True,
        check_interval_seconds: float = 0.8,
        heartbeat_seconds: float = 8.0,
        confirm_frames: int = 2,
        confirm_window_seconds: float = 5.0,
        cooldown_seconds: float = 60.0,
        vision_verifier: GeminiVisionVerifier | None = None,
        vision_gate_alerts: bool = False,
        on_alert: AlertCallback | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.detector = detector
        self.motion_detector = motion_detector
        self.timezone = timezone
        self.schedule_spec = schedule_spec
        self.enabled = enabled
        self.check_interval_seconds = check_interval_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.confirm_frames = max(1, confirm_frames)
        self.confirm_window_seconds = confirm_window_seconds
        self.cooldown_seconds = cooldown_seconds
        self.vision_verifier = vision_verifier
        self.vision_gate_alerts = vision_gate_alerts
        self.on_alert = on_alert

        self._last_check_at: float = 0.0
        self._last_ai_at: float = 0.0
        self._last_alert_at: float = 0.0
        self._suppressed_until: float = 0.0
        self._hits: deque[float] = deque()
        self._infer_lock = asyncio.Lock()
        self.total_ai_runs: int = 0
        self.total_alerts: int = 0

    def suppress_for_ptz(self, duration_seconds: float, *, now_monotonic: float | None = None) -> None:
        """Pause AI/motion triggers while the camera motor sweeps and settles."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        self._suppressed_until = max(self._suppressed_until, now + max(0.0, duration_seconds))
        self._hits.clear()
        self.motion_detector.reset()

    def is_armed(self, now: datetime | None = None) -> bool:
        if not self.enabled:
            return False
        current = now or datetime.now(self.timezone)
        return is_in_schedule(self.schedule_spec, current)

    def _is_aborted(self, now_monotonic: float | None) -> bool:
        if not self.enabled:
            return True
        current_mono = time.monotonic() if now_monotonic is None else now_monotonic
        return current_mono < self._suppressed_until

    async def process_frame(self, frame_bgr: np.ndarray, *, now_monotonic: float | None = None) -> SuspectAlert | None:
        """Inspect a BGR frame if armed and interval allows. Returns SuspectAlert if triggered."""
        now_dt = datetime.now(self.timezone)
        if not self.is_armed(now_dt):
            return None

        now = time.monotonic() if now_monotonic is None else now_monotonic
        if now < self._suppressed_until:
            return None
        if now - self._last_check_at < self.check_interval_seconds:
            return None
        if self._infer_lock.locked():
            return None

        async with self._infer_lock:
            self._last_check_at = now
            motion = await asyncio.to_thread(self.motion_detector.update, frame_bgr)

            if getattr(self.detector, "name", "") == "motion":
                if not motion.has_motion:
                    return None
                self._last_ai_at = now
                self.total_ai_runs += 1
                conf = min(0.99, motion.motion_ratio * 10.0)
                detections = [
                    Detection(label="motion", confidence=conf, bbox=box)
                    for box in motion.boxes
                ]
            else:
                need_ai = (
                    motion.has_motion
                    or bool(self._hits)
                    or (now - self._last_ai_at >= self.heartbeat_seconds)
                )
                if not need_ai:
                    return None

                self._last_ai_at = now
                self.total_ai_runs += 1
                detections = await asyncio.to_thread(self.detector.detect, frame_bgr)

            if self._is_aborted(now_monotonic):
                return None

            if not detections:
                return None

            self._hits.append(now)
            while self._hits and (now - self._hits[0] > self.confirm_window_seconds):
                self._hits.popleft()

            if len(self._hits) < self.confirm_frames:
                return None

            if self._last_alert_at > 0 and (now - self._last_alert_at < self.cooldown_seconds):
                return None

            header = f"{self.camera_name} | {now_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}"
            raw_jpeg = await asyncio.to_thread(encode_jpeg, frame_bgr)
            annotated_jpeg = await asyncio.to_thread(
                annotate_detections, frame_bgr, detections, header_text=header
            )

            verdict: VisionVerdict | None = None
            if self.vision_verifier is not None and self.vision_gate_alerts:
                verdict = await self.vision_verifier.analyze(raw_jpeg)
                if self._is_aborted(now_monotonic):
                    return None
                if not verdict.person_visible or not verdict.suspicious:
                    _LOGGER.info(
                        "Gemini gated alert on %s: %s",
                        self.camera_name,
                        verdict.summary,
                    )
                    self._hits.clear()
                    return None

            self._last_alert_at = now
            self._hits.clear()
            self.total_alerts += 1

            alert = SuspectAlert(
                camera_id=self.camera_id,
                camera_name=self.camera_name,
                timestamp=now_dt,
                detections=detections,
                annotated_jpeg=annotated_jpeg,
                raw_jpeg=raw_jpeg,
                motion_ratio=motion.motion_ratio,
                detector_backend=getattr(self.detector, "name", "ai"),
                vision_verdict=verdict,
            )

            if self.on_alert is not None:
                await self.on_alert(alert)
            return alert
