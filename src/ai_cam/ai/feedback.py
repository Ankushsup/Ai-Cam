"""Persistent false-alarm learning store and YOLO feedback dataset collector."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detector import Detection

_LOGGER = logging.getLogger(__name__)
_ALERT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,48}$")


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute intersection-over-union between two xyxy pixel boxes."""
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
class LearnedZone:
    """A persistent per-checkpoint false-alarm box stored across restarts."""

    zone_id: str
    camera_id: str
    view_key: str
    label: str
    bbox: tuple[int, int, int, int]
    confidence: float
    source: str
    hits: int
    created_at: float
    expires_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "camera_id": self.camera_id,
            "view_key": self.view_key,
            "label": self.label,
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "hits": self.hits,
            "created_at": round(self.created_at, 3),
            "expires_at": round(self.expires_at, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearnedZone | None:
        raw_bbox = data.get("bbox")
        if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
            return None
        try:
            bbox = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
            return cls(
                zone_id=str(data.get("zone_id") or uuid.uuid4().hex[:10]),
                camera_id=str(data["camera_id"]),
                view_key=str(data.get("view_key") or ""),
                label=str(data.get("label") or "person"),
                bbox=bbox,
                confidence=float(data.get("confidence", 0.5)),
                source=str(data.get("source") or "telegram_false"),
                hits=int(data.get("hits", 1)),
                created_at=float(data.get("created_at") or time.time()),
                expires_at=float(data.get("expires_at") or 0.0),
            )
        except (KeyError, TypeError, ValueError):
            return None


@dataclass(slots=True)
class PendingAlertRecord:
    """Metadata for a sent alert awaiting optional human verification."""

    alert_id: str
    camera_id: str
    camera_name: str
    view_key: str
    frame_shape: tuple[int, int]
    detections: list[Detection]
    timestamp_iso: str
    added_zone_ids: list[str]
    verdict: str = ""  # "", "false", "real"

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "view_key": self.view_key,
            "frame_shape": list(self.frame_shape),
            "detections": [
                {"label": d.label, "confidence": round(d.confidence, 4), "bbox": list(d.bbox)}
                for d in self.detections
            ],
            "timestamp_iso": self.timestamp_iso,
            "added_zone_ids": list(self.added_zone_ids),
            "verdict": self.verdict,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PendingAlertRecord | None:
        try:
            shape_raw = data.get("frame_shape") or [0, 0]
            dets = [
                Detection(
                    label=str(d["label"]),
                    confidence=float(d["confidence"]),
                    bbox=(int(d["bbox"][0]), int(d["bbox"][1]), int(d["bbox"][2]), int(d["bbox"][3])),
                )
                for d in (data.get("detections") or [])
            ]
            return cls(
                alert_id=str(data["alert_id"]),
                camera_id=str(data["camera_id"]),
                camera_name=str(data.get("camera_name") or data["camera_id"]),
                view_key=str(data.get("view_key") or ""),
                frame_shape=(int(shape_raw[0]), int(shape_raw[1])),
                detections=dets,
                timestamp_iso=str(data.get("timestamp_iso") or ""),
                added_zone_ids=[str(z) for z in (data.get("added_zone_ids") or [])],
                verdict=str(data.get("verdict") or ""),
            )
        except (KeyError, TypeError, ValueError, IndexError):
            return None


@dataclass(slots=True)
class FeedbackOutcome:
    """Result returned when processing a feedback button or undo action."""

    alert_id: str
    action: str
    camera_name: str
    zones_changed: int
    total_zones: int
    sample_saved: bool


class LearnedFeedbackStore:
    """Persists learned false-alarm zones and collects YOLO fine-tuning samples."""

    def __init__(
        self,
        *,
        zones_path: Path,
        dataset_dir: Path,
        max_pending: int = 60,
        default_ttl_seconds: float = 30.0 * 86400.0,
        gemini_auto_learn_hits: int = 2,
    ) -> None:
        self.zones_path = zones_path
        self.dataset_dir = dataset_dir
        self.max_pending = max(5, max_pending)
        self.default_ttl_seconds = max(0.0, default_ttl_seconds)
        self.gemini_auto_learn_hits = max(1, gemini_auto_learn_hits)

        self._zones: list[LearnedZone] = []
        self._pending: OrderedDict[str, PendingAlertRecord] = OrderedDict()
        # (camera_id, view_key, bbox) -> (reject_count, last_saved_at)
        self._gemini_rejects: dict[tuple[str, str, tuple[int, int, int, int]], tuple[int, float]] = {}

        self._pending_dir = self.dataset_dir / ".pending"
        self._load_zones()

    def _load_zones(self) -> None:
        if not self.zones_path.exists():
            self._zones = []
            return
        try:
            raw = json.loads(self.zones_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Failed to load learned zones from %s: %s", self.zones_path, exc)
            self._zones = []
            return
        now = time.time()
        loaded: list[LearnedZone] = []
        for item in raw.get("zones", []) if isinstance(raw, dict) else []:
            if not isinstance(item, dict):
                continue
            zone = LearnedZone.from_dict(item)
            if zone is None:
                continue
            if zone.expires_at > 0 and zone.expires_at <= now:
                continue
            loaded.append(zone)
        self._zones = loaded

    def _save_zones(self) -> None:
        self.zones_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"zones": [z.to_dict() for z in self._zones]}
        tmp_path = self.zones_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.zones_path)

    def _ensure_dataset_layout(self) -> None:
        for split in ("real", "false"):
            (self.dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        self._pending_dir.mkdir(parents=True, exist_ok=True)
        yaml_path = self.dataset_dir / "dataset.yaml"
        if not yaml_path.exists():
            yaml_path.write_text(
                "path: .\ntrain: images\nval: images\nnames:\n  0: person\n",
                encoding="utf-8",
            )

    @property
    def zones(self) -> tuple[LearnedZone, ...]:
        now = time.time()
        return tuple(z for z in self._zones if z.expires_at == 0 or z.expires_at > now)

    def match_zone(
        self,
        *,
        camera_id: str,
        view_key: str,
        det: Detection,
        now_wall: float | None = None,
    ) -> LearnedZone | None:
        now = time.time() if now_wall is None else now_wall
        expired = False
        active: list[LearnedZone] = []
        matched: LearnedZone | None = None
        for zone in self._zones:
            if zone.expires_at > 0 and zone.expires_at <= now:
                expired = True
                continue
            active.append(zone)
            if (
                matched is None
                and zone.camera_id == camera_id
                and zone.view_key == view_key
                and zone.label == det.label
                and bbox_iou(zone.bbox, det.bbox) >= 0.45
            ):
                matched = zone
        if expired:
            self._zones = active
            self._save_zones()
        return matched

    def _upsert_zone(
        self,
        *,
        camera_id: str,
        view_key: str,
        det: Detection,
        source: str,
        ttl_seconds: float | None = None,
    ) -> tuple[LearnedZone, bool]:
        now = time.time()
        ttl = self.default_ttl_seconds if ttl_seconds is None else max(0.0, ttl_seconds)
        expires_at = now + ttl if ttl > 0 else 0.0
        for zone in self._zones:
            if (
                zone.camera_id == camera_id
                and zone.view_key == view_key
                and zone.label == det.label
                and bbox_iou(zone.bbox, det.bbox) >= 0.45
            ):
                zone.confidence = max(zone.confidence, det.confidence)
                zone.hits += 1
                zone.source = source
                if expires_at > 0:
                    zone.expires_at = max(zone.expires_at, expires_at)
                return zone, False
        zone = LearnedZone(
            zone_id=uuid.uuid4().hex[:10],
            camera_id=camera_id,
            view_key=view_key,
            label=det.label,
            bbox=det.bbox,
            confidence=det.confidence,
            source=source,
            hits=1,
            created_at=now,
            expires_at=expires_at,
        )
        self._zones.append(zone)
        return zone, True

    def clear_zones(self, camera_id: str | None = None) -> int:
        if camera_id is None:
            removed = len(self._zones)
            self._zones.clear()
        else:
            before = len(self._zones)
            self._zones = [z for z in self._zones if z.camera_id != camera_id]
            removed = before - len(self._zones)
        if removed:
            self._save_zones()
        return removed

    def record_pending_alert(
        self,
        *,
        camera_id: str,
        camera_name: str,
        view_key: str,
        raw_jpeg: bytes,
        frame_shape: tuple[int, int],
        detections: list[Detection],
        timestamp: datetime | None = None,
    ) -> str:
        self._ensure_dataset_layout()
        ts = timestamp or datetime.now(UTC)
        alert_id = f"{ts.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
        shape = frame_shape
        if shape[0] <= 0 or shape[1] <= 0:
            shape = self._infer_jpeg_shape(raw_jpeg)

        rec = PendingAlertRecord(
            alert_id=alert_id,
            camera_id=camera_id,
            camera_name=camera_name,
            view_key=view_key,
            frame_shape=shape,
            detections=list(detections),
            timestamp_iso=ts.isoformat(),
            added_zone_ids=[],
        )
        self._pending[alert_id] = rec
        (self._pending_dir / f"{alert_id}.jpg").write_bytes(raw_jpeg)
        (self._pending_dir / f"{alert_id}.json").write_text(
            json.dumps(rec.to_dict()), encoding="utf-8"
        )
        while len(self._pending) > self.max_pending:
            old_id, _ = self._pending.popitem(last=False)
            self._delete_pending_files(old_id)
        self._prune_pending_disk()
        return alert_id

    def _delete_pending_files(self, alert_id: str) -> None:
        for ext in (".jpg", ".json"):
            path = self._pending_dir / f"{alert_id}{ext}"
            if path.exists():
                path.unlink(missing_ok=True)

    def _prune_pending_disk(self) -> None:
        metas = sorted(self._pending_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        while len(metas) > self.max_pending:
            old = metas.pop(0)
            self._delete_pending_files(old.stem)

    def _load_pending(self, alert_id: str) -> tuple[PendingAlertRecord, bytes] | None:
        if not _ALERT_ID_RE.fullmatch(alert_id):
            return None
        rec = self._pending.get(alert_id)
        jpg_path = self._pending_dir / f"{alert_id}.jpg"
        meta_path = self._pending_dir / f"{alert_id}.json"
        if rec is None and meta_path.exists():
            try:
                rec = PendingAlertRecord.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
                if rec is not None:
                    self._pending[alert_id] = rec
            except (OSError, json.JSONDecodeError):
                rec = None
        if rec is None:
            return None
        jpg_bytes = jpg_path.read_bytes() if jpg_path.exists() else b""
        return rec, jpg_bytes

    def _save_pending_meta(self, rec: PendingAlertRecord) -> None:
        if self._pending_dir.exists():
            (self._pending_dir / f"{rec.alert_id}.json").write_text(
                json.dumps(rec.to_dict()), encoding="utf-8"
            )

    @staticmethod
    def _infer_jpeg_shape(raw_jpeg: bytes) -> tuple[int, int]:
        if not raw_jpeg:
            return (0, 0)
        buf = np.frombuffer(raw_jpeg, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            return (0, 0)
        return (int(img.shape[0]), int(img.shape[1]))

    @staticmethod
    def _format_yolo_labels(
        detections: list[Detection], frame_shape: tuple[int, int]
    ) -> str:
        h, w = frame_shape[:2]
        if h <= 0 or w <= 0:
            return ""
        lines: list[str] = []
        for det in detections:
            if det.label != "person":
                continue
            x1, y1, x2, y2 = det.bbox
            cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / float(w)))
            cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / float(h)))
            bw = max(0.0, min(1.0, max(0, x2 - x1) / float(w)))
            bh = max(0.0, min(1.0, max(0, y2 - y1) / float(h)))
            if bw > 0 and bh > 0:
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return "\n".join(lines) + ("\n" if lines else "")

    def _write_dataset_sample(
        self,
        *,
        sample_id: str,
        split: str,
        raw_jpeg: bytes,
        detections: list[Detection],
        frame_shape: tuple[int, int],
        camera_id: str,
        camera_name: str,
        view_key: str,
        source: str,
        note: str = "",
    ) -> bool:
        if not raw_jpeg:
            return False
        self._ensure_dataset_layout()
        other = "real" if split == "false" else "false"
        (self.dataset_dir / "images" / other / f"{sample_id}.jpg").unlink(missing_ok=True)
        (self.dataset_dir / "labels" / other / f"{sample_id}.txt").unlink(missing_ok=True)

        img_path = self.dataset_dir / "images" / split / f"{sample_id}.jpg"
        lbl_path = self.dataset_dir / "labels" / split / f"{sample_id}.txt"
        img_path.write_bytes(raw_jpeg)
        if split == "false":
            lbl_path.write_text("", encoding="utf-8")
        else:
            shape = frame_shape if frame_shape[0] > 0 else self._infer_jpeg_shape(raw_jpeg)
            lbl_path.write_text(self._format_yolo_labels(detections, shape), encoding="utf-8")

        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "sample_id": sample_id,
            "split": split,
            "source": source,
            "camera_id": camera_id,
            "camera_name": camera_name,
            "view_key": view_key,
            "detections": [
                {"label": d.label, "confidence": round(d.confidence, 4), "bbox": list(d.bbox)}
                for d in detections
            ],
            "note": note,
        }
        manifest = self.dataset_dir / "manifest.jsonl"
        with manifest.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return True

    def apply_feedback(self, alert_id: str, action: str) -> FeedbackOutcome | None:
        loaded = self._load_pending(alert_id)
        if loaded is None:
            return None
        rec, raw_jpeg = loaded
        zones_changed = 0

        if action == "false":
            for det in rec.detections:
                zone, created = self._upsert_zone(
                    camera_id=rec.camera_id,
                    view_key=rec.view_key,
                    det=det,
                    source="telegram_false",
                )
                if created:
                    rec.added_zone_ids.append(zone.zone_id)
                zones_changed += 1
            if zones_changed:
                self._save_zones()
            saved = self._write_dataset_sample(
                sample_id=alert_id,
                split="false",
                raw_jpeg=raw_jpeg,
                detections=rec.detections,
                frame_shape=rec.frame_shape,
                camera_id=rec.camera_id,
                camera_name=rec.camera_name,
                view_key=rec.view_key,
                source="telegram_false",
            )
            rec.verdict = "false"
            self._save_pending_meta(rec)
            return FeedbackOutcome(
                alert_id=alert_id,
                action="false",
                camera_name=rec.camera_name,
                zones_changed=zones_changed,
                total_zones=len(self.zones),
                sample_saved=saved,
            )

        if action == "real":
            # Remove any false zone that overlaps a verified human box so it cannot suppress humans.
            before = len(self._zones)
            self._zones = [
                z
                for z in self._zones
                if not (
                    z.camera_id == rec.camera_id
                    and z.view_key == rec.view_key
                    and any(
                        z.label == d.label and bbox_iou(z.bbox, d.bbox) >= 0.45
                        for d in rec.detections
                    )
                )
            ]
            zones_changed = before - len(self._zones)
            if zones_changed:
                self._save_zones()
            saved = self._write_dataset_sample(
                sample_id=alert_id,
                split="real",
                raw_jpeg=raw_jpeg,
                detections=rec.detections,
                frame_shape=rec.frame_shape,
                camera_id=rec.camera_id,
                camera_name=rec.camera_name,
                view_key=rec.view_key,
                source="telegram_real",
            )
            rec.verdict = "real"
            rec.added_zone_ids.clear()
            self._save_pending_meta(rec)
            return FeedbackOutcome(
                alert_id=alert_id,
                action="real",
                camera_name=rec.camera_name,
                zones_changed=zones_changed,
                total_zones=len(self.zones),
                sample_saved=saved,
            )

        if action == "undo":
            if rec.added_zone_ids:
                remove_ids = set(rec.added_zone_ids)
                before = len(self._zones)
                self._zones = [z for z in self._zones if z.zone_id not in remove_ids]
                zones_changed = before - len(self._zones)
                if zones_changed:
                    self._save_zones()
                rec.added_zone_ids.clear()
            for split in ("real", "false"):
                (self.dataset_dir / "images" / split / f"{alert_id}.jpg").unlink(missing_ok=True)
                (self.dataset_dir / "labels" / split / f"{alert_id}.txt").unlink(missing_ok=True)
            rec.verdict = ""
            self._save_pending_meta(rec)
            return FeedbackOutcome(
                alert_id=alert_id,
                action="undo",
                camera_name=rec.camera_name,
                zones_changed=zones_changed,
                total_zones=len(self.zones),
                sample_saved=False,
            )

        return None

    def record_gemini_verdict(
        self,
        *,
        camera_id: str,
        camera_name: str,
        view_key: str,
        raw_jpeg: bytes,
        frame_shape: tuple[int, int],
        detections: list[Detection],
        person_visible: bool,
        summary: str = "",
    ) -> list[LearnedZone]:
        """Log Gemini-verified frames to dataset and auto-learn repeated false objects."""
        now = time.monotonic()
        learned: list[LearnedZone] = []
        split = "real" if person_visible else "false"
        should_write_sample = False

        if not person_visible:
            for det in detections:
                matched_key = next(
                    (
                        k
                        for k in self._gemini_rejects
                        if k[0] == camera_id
                        and k[1] == view_key
                        and bbox_iou(k[2], det.bbox) >= 0.45
                    ),
                    None,
                )
                key = matched_key or (camera_id, view_key, det.bbox)
                count, last_at = self._gemini_rejects.get(key, (0, 0.0))
                if last_at <= 0 or (now - last_at) >= 60.0:
                    count += 1
                    self._gemini_rejects[key] = (count, now)
                    should_write_sample = True
                if count >= self.gemini_auto_learn_hits:
                    zone, _created = self._upsert_zone(
                        camera_id=camera_id,
                        view_key=view_key,
                        det=det,
                        source="gemini_auto",
                    )
                    learned.append(zone)
            if learned:
                self._save_zones()
        else:
            should_write_sample = True

        if should_write_sample:
            sample_id = f"gem_{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
            self._write_dataset_sample(
                sample_id=sample_id,
                split=split,
                raw_jpeg=raw_jpeg,
                detections=detections,
                frame_shape=frame_shape,
                camera_id=camera_id,
                camera_name=camera_name,
                view_key=view_key,
                source="gemini_vision",
                note=summary,
            )
        return learned

    def stats(self) -> dict[str, int]:
        real_dir = self.dataset_dir / "images" / "real"
        false_dir = self.dataset_dir / "images" / "false"
        real_count = len(list(real_dir.glob("*.jpg"))) if real_dir.exists() else 0
        false_count = len(list(false_dir.glob("*.jpg"))) if false_dir.exists() else 0
        return {
            "zones": len(self.zones),
            "real_samples": real_count,
            "false_samples": false_count,
        }
