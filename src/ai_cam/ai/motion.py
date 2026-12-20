"""Lightweight OpenCV motion detector to gate heavy AI inference."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(slots=True)
class MotionResult:
    has_motion: bool
    motion_ratio: float
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


class MotionDetector:
    """Adaptive background-subtraction motion gate."""

    def __init__(
        self,
        *,
        sensitivity: float = 25.0,
        min_area_ratio: float = 0.008,
        alpha: float = 0.08,
        analysis_width: int = 320,
    ) -> None:
        self.sensitivity = max(5.0, sensitivity)
        self.min_area_ratio = max(0.0005, min_area_ratio)
        self.alpha = max(0.01, min(0.5, alpha))
        self.analysis_width = max(160, analysis_width)
        self._bg: np.ndarray | None = None

    def reset(self) -> None:
        self._bg = None

    def update(self, frame_bgr: np.ndarray) -> MotionResult:
        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_w == 0 or orig_h == 0:
            return MotionResult(has_motion=False, motion_ratio=0.0)

        scale = self.analysis_width / float(orig_w)
        small_w = self.analysis_width
        small_h = max(1, int(round(orig_h * scale)))

        small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)

        if self._bg is None or self._bg.shape != blurred.shape:
            self._bg = blurred.astype("float32")
            return MotionResult(has_motion=False, motion_ratio=0.0)

        delta = cv2.absdiff(blurred, cv2.convertScaleAbs(self._bg))
        cv2.accumulateWeighted(blurred.astype("float32"), self._bg, self.alpha)

        _, thresh = cv2.threshold(delta, self.sensitivity, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        frame_area = float(small_w * small_h)
        min_area = frame_area * self.min_area_ratio
        inv_scale_x = orig_w / float(small_w)
        inv_scale_y = orig_h / float(small_h)

        boxes: list[tuple[int, int, int, int]] = []
        changed_area = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            changed_area += area
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append(
                (
                    int(x * inv_scale_x),
                    int(y * inv_scale_y),
                    int((x + w) * inv_scale_x),
                    int((y + h) * inv_scale_y),
                )
            )

        ratio = min(1.0, changed_area / frame_area)
        return MotionResult(has_motion=bool(boxes), motion_ratio=ratio, boxes=boxes)
