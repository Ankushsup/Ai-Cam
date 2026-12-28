"""Pluggable object/person detectors for surveillance frames."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .motion import MotionDetector

_LOGGER = logging.getLogger(__name__)

# Standard COCO-80 class names (used by ONNX YOLO backend without ultralytics).
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


class ObjectDetector(Protocol):
    name: str

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run detection synchronously on one BGR uint8 image."""


class UltralyticsDetector:
    """YOLO person/object detector powered by ``ultralytics``."""

    name = "yolo"

    def __init__(
        self,
        *,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.45,
        target_classes: tuple[str, ...] = ("person",),
    ) -> None:
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self.model = YOLO(model_path)
        # Multiple camera pipelines can call detect() concurrently via asyncio.to_thread.
        self._predict_lock = threading.Lock()
        self.confidence = confidence
        self.target_classes = {c.lower() for c in target_classes}

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        with self._predict_lock:
            results = self.model.predict(frame_bgr, conf=self.confidence, verbose=False)
        out: list[Detection] = []
        for res in results:
            names = res.names or {}
            boxes = res.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_idx = int(box.cls[0].item())
                label = str(names.get(cls_idx, cls_idx)).lower()
                if self.target_classes and label not in self.target_classes:
                    continue
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = (round(v) for v in box.xyxy[0].tolist())
                out.append(Detection(label=label, confidence=conf, bbox=(x1, y1, x2, y2)))
        return out


class OnnxYoloDetector:
    """Lightweight YOLO ONNX detector (no PyTorch dependency)."""

    name = "onnx"

    def __init__(
        self,
        *,
        model_path: str,
        confidence: float = 0.45,
        iou_threshold: float = 0.45,
        target_classes: tuple[str, ...] = ("person",),
        input_size: int = 640,
    ) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        if not Path(model_path).exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self._predict_lock = threading.Lock()
        self.input_name = self.session.get_inputs()[0].name
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.target_classes = {c.lower() for c in target_classes}
        self.input_size = input_size

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_h == 0 or orig_w == 0:
            return []

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR
        )
        blob = resized.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        with self._predict_lock:
            outputs = self.session.run(None, {self.input_name: blob})[0]
        # Expect (1, 4+C, N) for YOLOv8/YOLO11 ONNX exports
        preds = np.squeeze(outputs, axis=0)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T  # -> (N, 4+C)

        boxes_xywh: list[list[int]] = []
        scores: list[float] = []
        labels: list[str] = []

        scale_x = orig_w / float(self.input_size)
        scale_y = orig_h / float(self.input_size)

        for row in preds:
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf < self.confidence:
                continue
            label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
            if self.target_classes and label not in self.target_classes:
                continue
            cx, cy, w, h = row[:4]
            x1 = int((cx - w / 2.0) * scale_x)
            y1 = int((cy - h / 2.0) * scale_y)
            bw = int(w * scale_x)
            bh = int(h * scale_y)
            boxes_xywh.append([x1, y1, bw, bh])
            scores.append(conf)
            labels.append(label)

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh, scores, self.confidence, self.iou_threshold
        )
        out: list[Detection] = []
        for idx in np.array(indices).flatten():
            x, y, bw, bh = boxes_xywh[int(idx)]
            out.append(
                Detection(
                    label=labels[int(idx)],
                    confidence=scores[int(idx)],
                    bbox=(
                        max(0, x),
                        max(0, y),
                        min(orig_w, x + bw),
                        min(orig_h, y + bh),
                    ),
                )
            )
        return out


class MotionOnlyDetector:
    """Fallback detector when YOLO/ONNX runtime is not installed."""

    name = "motion"

    def __init__(
        self,
        *,
        sensitivity: float = 25.0,
        min_area_ratio: float = 0.015,
    ) -> None:
        self._motion = MotionDetector(
            sensitivity=sensitivity, min_area_ratio=min_area_ratio
        )
        self._lock = threading.Lock()

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        with self._lock:
            res = self._motion.update(frame_bgr)
        if not res.has_motion:
            return []
        return [
            Detection(label="motion", confidence=min(0.99, res.motion_ratio * 10), bbox=box)
            for box in res.boxes
        ]


def create_detector(
    *,
    backend: str = "auto",
    model_path: str = "yolo11n.pt",
    confidence: float = 0.45,
    target_classes: tuple[str, ...] = ("person",),
    motion_sensitivity: float = 25.0,
    motion_min_area_ratio: float = 0.008,
) -> ObjectDetector:
    """Instantiate the requested AI detector with safe fallback on ``auto``."""
    choice = backend.lower()

    if choice in {"yolo", "auto"}:
        try:
            det = UltralyticsDetector(
                model_path=model_path,
                confidence=confidence,
                target_classes=target_classes,
            )
            _LOGGER.info("Loaded Ultralytics YOLO detector (%s)", model_path)
            return det
        except ImportError:
            if choice == "yolo":
                raise
            _LOGGER.info("ultralytics not installed; checking ONNX / motion fallback")
        except Exception as exc:
            if choice == "yolo":
                raise
            _LOGGER.warning("Could not load YOLO (%s); falling back", exc)

    if choice in {"onnx", "auto"} and model_path.endswith(".onnx"):
        try:
            det_onnx = OnnxYoloDetector(
                model_path=model_path,
                confidence=confidence,
                target_classes=target_classes,
            )
            _LOGGER.info("Loaded ONNX YOLO detector (%s)", model_path)
            return det_onnx
        except ImportError:
            if choice == "onnx":
                raise
        except Exception as exc:
            if choice == "onnx":
                raise
            _LOGGER.warning("Could not load ONNX model (%s); falling back", exc)

    _LOGGER.warning(
        "Using OpenCV motion-only fallback detector (install requirements-ai.txt for YOLO)"
    )
    return MotionOnlyDetector(
        sensitivity=motion_sensitivity,
        min_area_ratio=max(0.012, motion_min_area_ratio),
    )


def encode_jpeg(frame_bgr: np.ndarray, *, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG")
    return buf.tobytes()


def annotate_detections(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    *,
    header_text: str = "",
) -> bytes:
    """Draw detection bounding boxes and header onto a copy and return JPEG bytes."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        color = (0, 0, 255) if det.label == "person" else (0, 180, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        caption = f"{det.label} {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, label_y - th - 8), (x1 + tw + 8, label_y), color, -1)
        cv2.putText(
            canvas,
            caption,
            (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if header_text:
        cv2.rectangle(canvas, (0, 0), (w, 28), (15, 15, 15), -1)
        cv2.putText(
            canvas,
            header_text,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return encode_jpeg(canvas)
