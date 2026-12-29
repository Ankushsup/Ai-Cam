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
from .feedback import LearnedFeedbackStore
from .motion import MotionDetector
from .vision import GeminiVisionVerifier, VisionVerdict

_LOGGER = logging.getLogger(__name__)


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass(slots=True)
class _StaticAnchor:
    view_key: str
    label: str
    bbox: tuple[int, int, int, int]
    confidence: float
    last_seen_at: float
    off_view_since: float = 0.0


@dataclass(slots=True)
class _IgnoredZone:
    view_key: str
    label: str
    bbox: tuple[int, int, int, int]
    expires_at: float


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
    frame_shape: tuple[int, int] = (0, 0)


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
        static_confidence: float = 0.0,
        stationary_suppress_seconds: float = 25.0,
        min_person_height_ratio: float = 0.12,
        min_person_area_ratio: float = 0.0032,
        gemini_reject_suppress_seconds: float = 120.0,
        get_view_key: Callable[[], str] | None = None,
        vision_verifier: GeminiVisionVerifier | None = None,
        vision_gate_alerts: bool = False,
        feedback_store: LearnedFeedbackStore | None = None,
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
        self.static_confidence = max(0.0, static_confidence)
        self.stationary_suppress_seconds = max(0.0, stationary_suppress_seconds)
        self.min_person_height_ratio = max(0.0, min_person_height_ratio)
        self.min_person_area_ratio = max(0.0, min_person_area_ratio)
        self.gemini_reject_suppress_seconds = max(0.0, gemini_reject_suppress_seconds)
        self.get_view_key = get_view_key
        self.vision_verifier = vision_verifier
        self.vision_gate_alerts = vision_gate_alerts
        self.feedback_store = feedback_store
        self.on_alert = on_alert

        self._last_check_at: float = 0.0
        self._last_ai_at: float = 0.0
        self._last_alert_at: float = 0.0
        self._suppressed_until: float = 0.0
        self._hits: deque[float] = deque()
        self._static_anchors: list[_StaticAnchor] = []
        self._ignored_zones: list[_IgnoredZone] = []
        self._last_alert_context: tuple[str, list[Detection]] | None = None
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

    def _current_view_key(self) -> str:
        return self.get_view_key() if self.get_view_key is not None else ""

    def ignore_last_alert(
        self, *, ttl_seconds: float = 21600.0, now_monotonic: float | None = None
    ) -> int:
        """Suppress detections matching the most recent alert's boxes for *ttl_seconds*."""
        if self._last_alert_context is None:
            return 0
        now = time.monotonic() if now_monotonic is None else now_monotonic
        view_key, dets = self._last_alert_context
        expires_at = now + max(60.0, ttl_seconds)
        added = 0
        for det in dets:
            self._ignored_zones.append(
                _IgnoredZone(view_key=view_key, label=det.label, bbox=det.bbox, expires_at=expires_at)
            )
            added += 1
        self._hits.clear()
        return added

    def clear_ignored_zones(self) -> int:
        """Clear muted false-alarm regions and stationary suppression anchors."""
        count = len(self._ignored_zones)
        self._ignored_zones.clear()
        self._static_anchors.clear()
        return count

    def _is_tiny_distant_person(
        self,
        det: Detection,
        frame_shape: tuple[int, ...],
        has_overlap: bool,
    ) -> bool:
        if det.label != "person":
            return False
        if getattr(self.detector, "name", "") == "motion":
            return False
        if self.min_person_height_ratio <= 0 and self.min_person_area_ratio <= 0:
            return False
        if len(frame_shape) < 2 or frame_shape[0] <= 0 or frame_shape[1] <= 0:
            return False
        if has_overlap and det.confidence >= 0.85:
            return False

        frame_h, frame_w = frame_shape[:2]
        x1, y1, x2, y2 = det.bbox
        box_w = max(0, x2 - x1)
        box_h = max(0, y2 - y1)
        height_ratio = box_h / float(frame_h)
        area_ratio = (box_w * box_h) / float(frame_w * frame_h)

        too_short = (
            self.min_person_height_ratio > 0 and height_ratio < self.min_person_height_ratio
        )
        too_tiny = self.min_person_area_ratio > 0 and area_ratio < self.min_person_area_ratio
        if self.min_person_height_ratio > 0 and self.min_person_area_ratio > 0:
            return too_short and too_tiny
        return too_short or too_tiny

    def _prune_static_anchors(self, now: float, view_key: str) -> None:
        if self.stationary_suppress_seconds <= 0:
            self._static_anchors.clear()
            return
        kept: list[_StaticAnchor] = []
        for a in self._static_anchors:
            if a.view_key != view_key:
                # Freeze active-view expiry while PTZ patrol points elsewhere (up to 1h off-view).
                if a.off_view_since <= 0:
                    a.off_view_since = now
                if now - a.off_view_since <= 3600.0:
                    a.last_seen_at = now
                    kept.append(a)
            else:
                a.off_view_since = 0.0
                if now - a.last_seen_at <= self.stationary_suppress_seconds:
                    kept.append(a)
        self._static_anchors = kept

    def _filter_detections(
        self,
        detections: list[Detection],
        motion_boxes: list[tuple[int, int, int, int]],
        now: float,
        view_key: str,
        frame_shape: tuple[int, ...],
    ) -> list[Detection]:
        self._ignored_zones = [z for z in self._ignored_zones if z.expires_at > now]
        self._prune_static_anchors(now, view_key)

        is_motion_backend = getattr(self.detector, "name", "") == "motion"
        confirming_in_progress = bool(self._hits)
        fresh: list[Detection] = []
        for det in detections:
            if any(
                z.view_key == view_key
                and z.label == det.label
                and _bbox_iou(z.bbox, det.bbox) >= 0.45
                for z in self._ignored_zones
            ):
                continue

            has_overlap = any(_boxes_overlap(det.bbox, mbox) for mbox in motion_boxes)
            if self.feedback_store is not None:
                learned = self.feedback_store.match_zone(
                    camera_id=self.camera_id,
                    view_key=view_key,
                    det=det,
                )
                # Always allow high-confidence moving humans past muted spots.
                if learned is not None and not (has_overlap and det.confidence >= 0.82):
                    continue
            if self._is_tiny_distant_person(det, frame_shape, has_overlap):
                continue
            if (
                not is_motion_backend
                and self.static_confidence > 0
                and not confirming_in_progress
                and not has_overlap
                and det.confidence < self.static_confidence
            ):
                continue

            matched_anchor = next(
                (
                    a
                    for a in self._static_anchors
                    if a.view_key == view_key
                    and a.label == det.label
                    and _bbox_iou(a.bbox, det.bbox) >= 0.50
                ),
                None,
            )
            if matched_anchor is not None:
                strong_person_override = (
                    has_overlap
                    and det.confidence >= max(0.82, matched_anchor.confidence + 0.15)
                )
                if not strong_person_override:
                    matched_anchor.last_seen_at = now
                    continue

            fresh.append(det)
        return fresh

    async def process_frame(
        self, frame_bgr: np.ndarray, *, now_monotonic: float | None = None
    ) -> SuspectAlert | None:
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
            while self._hits and (now - self._hits[0] > self.confirm_window_seconds):
                self._hits.popleft()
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

            view_key = self._current_view_key()
            fresh_detections = self._filter_detections(
                detections, motion.boxes, now, view_key, frame_bgr.shape
            )
            if not fresh_detections:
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
                annotate_detections, frame_bgr, fresh_detections, header_text=header
            )

            verdict: VisionVerdict | None = None
            if self.vision_verifier is not None and self.vision_gate_alerts:
                verdict = await self.vision_verifier.analyze(raw_jpeg)
                if self._is_aborted(now_monotonic):
                    return None
                if self.feedback_store is not None:
                    self.feedback_store.record_gemini_verdict(
                        camera_id=self.camera_id,
                        camera_name=self.camera_name,
                        view_key=view_key,
                        raw_jpeg=raw_jpeg,
                        frame_shape=(int(frame_bgr.shape[0]), int(frame_bgr.shape[1])),
                        detections=fresh_detections,
                        person_visible=verdict.person_visible,
                        summary=verdict.summary,
                    )
                if not verdict.person_visible:
                    _LOGGER.info(
                        "Gemini gated non-human detection on %s: %s",
                        self.camera_name,
                        verdict.summary,
                    )
                    if self.gemini_reject_suppress_seconds > 0:
                        expires_at = now + self.gemini_reject_suppress_seconds
                        for det in fresh_detections:
                            self._ignored_zones.append(
                                _IgnoredZone(
                                    view_key=view_key,
                                    label=det.label,
                                    bbox=det.bbox,
                                    expires_at=expires_at,
                                )
                            )
                    self._hits.clear()
                    return None

            self._last_alert_at = now
            self._hits.clear()
            self.total_alerts += 1
            self._last_alert_context = (view_key, list(fresh_detections))
            if self.stationary_suppress_seconds > 0:
                for det in fresh_detections:
                    self._static_anchors.append(
                        _StaticAnchor(
                            view_key=view_key,
                            label=det.label,
                            bbox=det.bbox,
                            confidence=det.confidence,
                            last_seen_at=now,
                        )
                    )

            alert = SuspectAlert(
                camera_id=self.camera_id,
                camera_name=self.camera_name,
                timestamp=now_dt,
                detections=fresh_detections,
                annotated_jpeg=annotated_jpeg,
                raw_jpeg=raw_jpeg,
                motion_ratio=motion.motion_ratio,
                detector_backend=getattr(self.detector, "name", "ai"),
                vision_verdict=verdict,
                frame_shape=(int(frame_bgr.shape[0]), int(frame_bgr.shape[1])),
            )

            if self.on_alert is not None:
                await self.on_alert(alert)
            return alert
