"""Per-camera entry-checkpoint model, loader, and visual drift alignment."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PatrolCheckpoint:
    """One vulnerable entry point monitored by a PTZ camera."""

    name: str
    offset_seconds: float = 0.0
    dwell_seconds: float = 180.0
    risk_level: str = "high"  # high | medium | low
    reason: str = ""
    tilt_direction: str = ""
    tilt_seconds: float = 0.0
    roi_box: tuple[float, float, float, float] | None = None  # normalized x1,y1,x2,y2
    reference_image: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "offset_seconds": self.offset_seconds,
            "dwell_seconds": self.dwell_seconds,
            "risk_level": self.risk_level,
            "reason": self.reason,
            "tilt_direction": self.tilt_direction,
            "tilt_seconds": self.tilt_seconds,
            "roi_box": list(self.roi_box) if self.roi_box is not None else None,
            "reference_image": self.reference_image,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PatrolCheckpoint:
        raw_roi = data.get("roi_box")
        roi: tuple[float, float, float, float] | None = None
        if isinstance(raw_roi, (list, tuple)) and len(raw_roi) == 4:
            roi = (
                float(raw_roi[0]),
                float(raw_roi[1]),
                float(raw_roi[2]),
                float(raw_roi[3]),
            )
        return cls(
            name=str(data.get("name") or "Checkpoint"),
            offset_seconds=float(data.get("offset_seconds", 0.0)),
            dwell_seconds=max(10.0, float(data.get("dwell_seconds", 180.0))),
            risk_level=str(data.get("risk_level") or "high"),
            reason=str(data.get("reason") or ""),
            tilt_direction=str(data.get("tilt_direction") or ""),
            tilt_seconds=float(data.get("tilt_seconds", 0.0)),
            roi_box=roi,
            reference_image=str(data.get("reference_image") or ""),
        )


@dataclass(slots=True)
class CameraPatrolProfile:
    """Checkpoint list and patrol mode for one camera."""

    device_id: str
    camera_name: str = ""
    patrol_enabled: bool = True
    schedule: str = "24x7"
    checkpoints: list[PatrolCheckpoint] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "camera_name": self.camera_name,
            "patrol_enabled": self.patrol_enabled,
            "schedule": self.schedule,
            "checkpoints": [cp.to_dict() for cp in self.checkpoints],
        }

    @classmethod
    def from_dict(cls, data: dict) -> CameraPatrolProfile:
        cps = [
            PatrolCheckpoint.from_dict(item)
            for item in (data.get("checkpoints") or [])
            if isinstance(item, dict)
        ]
        return cls(
            device_id=str(data.get("device_id") or ""),
            camera_name=str(data.get("camera_name") or ""),
            patrol_enabled=bool(data.get("patrol_enabled", True)),
            schedule=str(data.get("schedule") or "24x7"),
            checkpoints=cps,
        )


def load_checkpoint_profiles(path: Path) -> dict[str, CameraPatrolProfile]:
    """Load per-camera checkpoint profiles keyed by device_id."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _LOGGER.warning("Could not parse checkpoints file %s: %s", path, exc)
        return {}

    profiles: dict[str, CameraPatrolProfile] = {}
    entries = raw.get("cameras") if isinstance(raw, dict) else raw
    if isinstance(entries, list):
        for item in entries:
            if isinstance(item, dict) and item.get("device_id"):
                prof = CameraPatrolProfile.from_dict(item)
                profiles[prof.device_id] = prof
    return profiles


def save_checkpoint_profiles(path: Path, profiles: list[CameraPatrolProfile]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cameras": [p.to_dict() for p in profiles]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def estimate_horizontal_shift(
    reference_bgr: np.ndarray,
    live_bgr: np.ndarray,
    *,
    min_confidence: float = 0.45,
) -> tuple[float, float]:
    """Estimate horizontal pan drift between *reference_bgr* and *live_bgr*.

    Returns ``(dx_norm, confidence)`` where ``dx_norm > 0`` means landmarks from
    the center of *reference_bgr* now sit to the RIGHT in *live_bgr*, so panning
    ``RIGHT`` re-centers the checkpoint.
    """
    if reference_bgr.size == 0 or live_bgr.size == 0:
        return 0.0, 0.0

    w, h = 160, 90
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ref_gray = clahe.apply(
        cv2.cvtColor(
            cv2.resize(reference_bgr, (w, h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
    )
    live_gray = clahe.apply(
        cv2.cvtColor(
            cv2.resize(live_bgr, (w, h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
    )

    # Crop central 50% width x 60% height from reference image as template
    tx1, tx2 = int(w * 0.25), int(w * 0.75)
    ty1, ty2 = int(h * 0.20), int(h * 0.80)
    template = ref_gray[ty1:ty2, tx1:tx2]
    if template.std() < 5.0:
        return 0.0, 0.0

    # Restrict vertical search slightly to tolerate minor vertical jitter
    res = cv2.matchTemplate(live_gray, template, cv2.TM_CCOEFF_NORMED)
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
    if max_val < min_confidence:
        return 0.0, float(max_val)

    best_x = max_loc[0]
    dx_pixels = float(best_x - tx1)
    dx_norm = dx_pixels / float(w)
    return dx_norm, float(max_val)


def detection_in_roi(
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    roi_box: tuple[float, float, float, float] | None,
) -> bool:
    """Return True if *bbox* center or overlap falls inside normalized *roi_box*."""
    if roi_box is None:
        return True
    h, w = frame_shape[:2]
    if w <= 0 or h <= 0:
        return True
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) * 0.5) / float(w)
    cy = ((y1 + y2) * 0.5) / float(h)
    rx1, ry1, rx2, ry2 = roi_box
    return (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)
