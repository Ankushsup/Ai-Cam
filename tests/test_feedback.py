"""Tests for persistent false-alarm learning and YOLO feedback dataset collection."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ai_cam.ai.detector import Detection, encode_jpeg
from ai_cam.ai.feedback import LearnedFeedbackStore
from ai_cam.ai.motion import MotionDetector
from ai_cam.ai.pipeline import SurveillancePipeline, SuspectAlert


def test_feedback_store_persists_zones_dataset_and_undo(tmp_path: Path, blank_frame: np.ndarray) -> None:
    zones_path = tmp_path / "learned_zones.json"
    dataset_dir = tmp_path / "feedback_dataset"
    store = LearnedFeedbackStore(zones_path=zones_path, dataset_dir=dataset_dir)

    raw_jpeg = encode_jpeg(blank_frame)
    det = Detection("person", 0.68, (10, 20, 90, 200))
    alert_id = store.record_pending_alert(
        camera_id="cam1",
        camera_name="Terrace Camera",
        view_key="Terrace left",
        raw_jpeg=raw_jpeg,
        frame_shape=(360, 640),
        detections=[det],
        timestamp=datetime(2026, 12, 30, 1, 0, tzinfo=UTC),
    )

    # Bad / traversal IDs are rejected safely
    assert store.apply_feedback("../bad_id", "false") is None

    # Mark false alarm -> saves learned zone + empty hard-negative label
    out_false = store.apply_feedback(alert_id, "false")
    assert out_false is not None
    assert out_false.zones_changed == 1
    assert out_false.sample_saved is True
    assert (dataset_dir / "dataset.yaml").exists()
    assert (dataset_dir / "images" / "false" / f"{alert_id}.jpg").exists()
    assert (dataset_dir / "labels" / "false" / f"{alert_id}.txt").read_text(encoding="utf-8") == ""

    # Simulate daemon restart: new store instance loads persisted zone from disk
    reloaded = LearnedFeedbackStore(zones_path=zones_path, dataset_dir=dataset_dir)
    assert reloaded.match_zone(
        camera_id="cam1",
        view_key="Terrace left",
        det=Detection("person", 0.72, (12, 22, 88, 198)),
    ) is not None
    assert reloaded.stats() == {"zones": 1, "real_samples": 0, "false_samples": 1}

    # Undo removes persisted zone and negative sample
    out_undo = reloaded.apply_feedback(alert_id, "undo")
    assert out_undo is not None
    assert len(reloaded.zones) == 0
    assert not (dataset_dir / "images" / "false" / f"{alert_id}.jpg").exists()

    # Re-apply false, then verify as real human -> un-mutes zone and writes normalized YOLO label
    assert reloaded.apply_feedback(alert_id, "false") is not None
    assert len(reloaded.zones) == 1
    out_real = reloaded.apply_feedback(alert_id, "real")
    assert out_real is not None
    assert len(reloaded.zones) == 0
    lbl_text = (dataset_dir / "labels" / "real" / f"{alert_id}.txt").read_text(encoding="utf-8").strip()
    assert lbl_text.startswith("0 ")
    parts = [float(x) for x in lbl_text.split()]
    assert len(parts) == 5 and parts[0] == 0.0
    assert (dataset_dir / "manifest.jsonl").exists()


def test_gemini_auto_learns_repeated_false_object(tmp_path: Path, blank_frame: np.ndarray) -> None:
    store = LearnedFeedbackStore(
        zones_path=tmp_path / "learned_zones.json",
        dataset_dir=tmp_path / "dataset",
        gemini_auto_learn_hits=2,
    )
    store._gemini_rejects[("cam1", "Terrace right", (400, 80, 480, 220))] = (1, 0.0)
    raw_jpeg = encode_jpeg(blank_frame)
    learned = store.record_gemini_verdict(
        camera_id="cam1",
        camera_name="Terrace Camera",
        view_key="Terrace right",
        raw_jpeg=raw_jpeg,
        frame_shape=(360, 640),
        detections=[Detection("person", 0.72, (402, 82, 482, 222))],
        person_visible=False,
        summary="Hanging shirt on railing.",
    )
    assert len(learned) == 1
    assert learned[0].source == "gemini_auto"
    raw = json.loads((tmp_path / "learned_zones.json").read_text(encoding="utf-8"))
    assert len(raw["zones"]) == 1


async def test_pipeline_uses_learned_zones_but_allows_moving_human_override(
    tmp_path: Path, blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _StubDet:
        name = "yolo"

        def __init__(self) -> None:
            self.dets = [Detection("person", 0.80, (240, 80, 360, 280))]

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return list(self.dets)

    store = LearnedFeedbackStore(
        zones_path=tmp_path / "learned_zones.json",
        dataset_dir=tmp_path / "feedback_dataset",
    )
    alert_id = store.record_pending_alert(
        camera_id="cam1",
        camera_name="Terrace Camera",
        view_key="Terrace left",
        raw_jpeg=encode_jpeg(blank_frame),
        frame_shape=(360, 640),
        detections=[Detection("person", 0.75, (240, 80, 360, 280))],
    )
    store.apply_feedback(alert_id, "false")

    det = _StubDet()
    md = MotionDetector(sensitivity=20.0, min_area_ratio=0.01)
    md.update(blank_frame)

    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Terrace Camera",
        detector=det,
        motion_detector=md,
        timezone=ZoneInfo("UTC"),
        check_interval_seconds=0.1,
        heartbeat_seconds=0.5,
        confirm_frames=1,
        static_confidence=0.78,
        get_view_key=lambda: "Terrace left",
        feedback_store=store,
        on_alert=on_alert,
    )

    # Static re-detection (and even weak sway below 0.82) remains muted across restart
    assert await pipeline.process_frame(blank_frame, now_monotonic=5.0) is None
    det.dets = [Detection("person", 0.70, (240, 80, 360, 280))]
    assert await pipeline.process_frame(person_frame, now_monotonic=6.0) is None
    assert alerts == []

    # High-confidence moving real human right in front of the muted spot breaks through
    md.update(blank_frame)
    det.dets = [Detection("person", 0.89, (240, 80, 360, 280))]
    assert await pipeline.process_frame(person_frame, now_monotonic=7.0) is not None
    assert len(alerts) == 1
