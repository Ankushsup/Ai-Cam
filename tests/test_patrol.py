"""Tests for cloud PTZ patrol controller and motion suppression."""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np

from ai_cam.ai.detector import Detection
from ai_cam.ai.motion import MotionDetector
from ai_cam.ai.pipeline import SurveillancePipeline
from ai_cam.sources.patrol import PtzPatrolController, build_sweep_sequence


class _StubPtzClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, float]] = []

    async def ptz_nudge(
        self, device_id: str, direction: str, duration_seconds: float = 1.0
    ) -> None:
        self.calls.append((device_id, direction, duration_seconds))


def test_build_sweep_sequence_is_balanced() -> None:
    seq = build_sweep_sequence(3)
    assert seq == ["RIGHT", "RIGHT", "LEFT", "LEFT"]
    assert seq.count("RIGHT") == seq.count("LEFT")


async def test_patrol_step_suppresses_motion_and_calls_ptz_nudge() -> None:
    client = _StubPtzClient()
    suppressed: list[float] = []

    patrol = PtzPatrolController(
        client=client,  # type: ignore[arg-type]
        device_id="dev1",
        camera_name="Terrace",
        timezone=ZoneInfo("Asia/Kolkata"),
        enabled=True,
        dwell_seconds=60.0,
        step_seconds=1.2,
        stops=3,
        settle_seconds=1.5,
        on_before_move=suppressed.append,
    )

    d1 = await patrol.step_once()
    d2 = await patrol.step_once()
    d3 = await patrol.step_once()
    assert [d1, d2, d3] == ["RIGHT", "RIGHT", "LEFT"]
    assert len(client.calls) == 3
    assert suppressed == [2.7, 2.7, 2.7]


async def test_pipeline_suppresses_detection_during_ptz_sweep(
    person_frame: np.ndarray,
) -> None:
    class _Det:
        name = "stub"

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return [Detection("person", 0.9, (0, 0, 100, 100))]

    pipeline = SurveillancePipeline(
        camera_id="dev1",
        camera_name="Terrace",
        detector=_Det(),
        motion_detector=MotionDetector(),
        timezone=ZoneInfo("Asia/Kolkata"),
        confirm_frames=1,
    )
    pipeline.suppress_for_ptz(3.0, now_monotonic=10.0)
    assert await pipeline.process_frame(person_frame, now_monotonic=11.5) is None
    assert await pipeline.process_frame(person_frame, now_monotonic=14.0) is not None


def test_checkpoint_profiles_roundtrip(tmp_path) -> None:
    from ai_cam.sources.checkpoints import (
        CameraPatrolProfile,
        PatrolCheckpoint,
        load_checkpoint_profiles,
        save_checkpoint_profiles,
    )

    path = tmp_path / "checkpoints.json"
    profiles = [
        CameraPatrolProfile(
            device_id="cam-1",
            camera_name="Outdoor Cam",
            patrol_enabled=True,
            schedule="24x7",
            checkpoints=[
                PatrolCheckpoint(
                    name="Front Doors",
                    offset_seconds=0.0,
                    dwell_seconds=240.0,
                    risk_level="high",
                    reason="Main entry",
                    roi_box=(0.1, 0.2, 0.8, 0.9),
                    reference_image="/tmp/ref1.jpg",
                )
            ],
        )
    ]
    save_checkpoint_profiles(path, profiles)
    loaded = load_checkpoint_profiles(path)
    assert "cam-1" in loaded
    cp = loaded["cam-1"].checkpoints[0]
    assert cp.name == "Front Doors"
    assert cp.dwell_seconds == 240.0
    assert cp.roi_box == (0.1, 0.2, 0.8, 0.9)
    assert cp.reference_image == "/tmp/ref1.jpg"


def test_detection_in_roi() -> None:
    from ai_cam.sources.checkpoints import detection_in_roi

    frame_shape = (360, 640, 3)
    roi = (0.4, 0.1, 0.95, 0.95)
    assert detection_in_roi((400, 100, 480, 220), frame_shape, roi) is True
    assert detection_in_roi((20, 100, 90, 220), frame_shape, roi) is False
    assert detection_in_roi((20, 100, 90, 220), frame_shape, None) is True


def test_estimate_horizontal_shift_detects_pan_offset() -> None:
    import cv2

    from ai_cam.sources.checkpoints import estimate_horizontal_shift

    ref = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(ref, (110, 45), (160, 130), (255, 255, 255), -1)
    cv2.circle(ref, (185, 85), 20, (190, 190, 190), -1)
    cv2.line(ref, (100, 60), (210, 120), (140, 140, 140), 4)

    # Shift landmarks 48px (~15% of 320px width) to the right
    shifted_right = np.roll(ref, shift=48, axis=1)
    dx, conf = estimate_horizontal_shift(ref, shifted_right)
    assert conf >= 0.75
    assert 0.10 <= dx <= 0.22


async def test_checkpoint_patrol_ping_pong_and_single_fixed() -> None:
    from ai_cam.sources.checkpoints import PatrolCheckpoint
    from ai_cam.sources.patrol import build_checkpoint_visit_order

    assert build_checkpoint_visit_order(3) == [0, 1, 2, 1]
    assert build_checkpoint_visit_order(2) == [0, 1]

    client = _StubPtzClient()
    cps = [
        PatrolCheckpoint(name="Zone A", offset_seconds=0.0, dwell_seconds=240.0),
        PatrolCheckpoint(name="Zone B", offset_seconds=1.5, dwell_seconds=120.0),
        PatrolCheckpoint(name="Zone C", offset_seconds=3.0, dwell_seconds=120.0),
    ]
    patrol = PtzPatrolController(
        client=client,  # type: ignore[arg-type]
        device_id="outdoor",
        camera_name="Outdoor Cam",
        timezone=ZoneInfo("Asia/Kolkata"),
        checkpoints=cps,
        settle_seconds=1.0,
    )
    assert patrol.current_checkpoint is not None
    assert patrol.current_checkpoint.name == "Zone A"
    assert patrol.is_scheduled_now() is True

    m1 = await patrol.step_once()
    m2 = await patrol.step_once()
    m3 = await patrol.step_once()
    assert m1 == "RIGHT->Zone B"
    assert m2 == "RIGHT->Zone C"
    assert m3 == "LEFT->Zone B"
    assert [(d, round(t, 2)) for _, d, t in client.calls] == [
        ("RIGHT", 1.5),
        ("RIGHT", 1.5),
        ("LEFT", 1.5),
    ]

    fixed = PtzPatrolController(
        client=client,  # type: ignore[arg-type]
        device_id="fixed",
        camera_name="Fixed",
        timezone=ZoneInfo("Asia/Kolkata"),
        checkpoints=[cps[0]],
    )
    assert fixed.is_scheduled_now() is False


async def test_checkpoint_drift_alignment_nudges_camera(tmp_path) -> None:
    from datetime import datetime

    import cv2

    from ai_cam.sources.checkpoints import PatrolCheckpoint

    ref = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(ref, (110, 45), (160, 130), (255, 255, 255), -1)
    cv2.circle(ref, (185, 85), 22, (200, 200, 200), -1)
    ref_path = tmp_path / "ref.jpg"
    cv2.imwrite(str(ref_path), ref)

    drifted_live = np.roll(ref, shift=48, axis=1)
    client = _StubPtzClient()
    patrol = PtzPatrolController(
        client=client,  # type: ignore[arg-type]
        device_id="dev-align",
        camera_name="Main Hall",
        timezone=ZoneInfo("Asia/Kolkata"),
        settle_seconds=0.5,
        checkpoints=[
            PatrolCheckpoint(name="Left Stairs", offset_seconds=-1.5),
            PatrolCheckpoint(
                name="Right Doors",
                offset_seconds=1.5,
                reference_image=str(ref_path),
            ),
        ],
        get_latest_frame=lambda: (drifted_live, datetime.now()),
    )
    await patrol.step_once()
    assert patrol.drift_corrections == 1
    assert len(client.calls) == 2
    assert client.calls[0][1] == "RIGHT"
    assert client.calls[0][2] == 3.0
    assert client.calls[1][1] == "RIGHT"


async def test_checkpoint_patrol_executes_vertical_tilt_moves() -> None:
    from ai_cam.sources.checkpoints import PatrolCheckpoint

    client = _StubPtzClient()
    patrol = PtzPatrolController(
        client=client,  # type: ignore[arg-type]
        device_id="terrace",
        camera_name="Terrace Camera",
        timezone=ZoneInfo("Asia/Kolkata"),
        settle_seconds=0.5,
        checkpoints=[
            PatrolCheckpoint(name="Skylight", offset_seconds=0.0),
            PatrolCheckpoint(
                name="Extreme Left Gate",
                offset_seconds=-2.5,
                tilt_direction="DOWN",
                tilt_seconds=0.8,
            ),
        ],
    )

    m1 = await patrol.step_once()
    assert m1 == "LEFT+DOWN->Extreme Left Gate"
    m2 = await patrol.step_once()
    assert m2 == "UP+RIGHT->Skylight"
    assert [(d, round(t, 2)) for _, d, t in client.calls] == [
        ("LEFT", 2.5),
        ("DOWN", 0.8),
        ("UP", 0.8),
        ("RIGHT", 2.5),
    ]


async def test_patrol_failed_pan_keeps_current_checkpoint() -> None:
    import pytest

    from ai_cam.sources.checkpoints import PatrolCheckpoint

    class _OfflineClient(_StubPtzClient):
        async def ptz_nudge(self, *_args, **_kwargs) -> None:
            raise ConnectionError("offline")

    cps = [PatrolCheckpoint(name=str(i), offset_seconds=float(i)) for i in range(3)]
    patrol = PtzPatrolController(
        client=_OfflineClient(),  # type: ignore[arg-type]
        device_id="dev",
        camera_name="test",
        timezone=ZoneInfo("UTC"),
        checkpoints=cps,
    )
    with pytest.raises(ConnectionError):
        await patrol.step_once()
    assert patrol.current_checkpoint is cps[0]
    assert patrol.moves_completed == 0


async def test_patrol_ignores_stale_frames_and_wakes_immediately(tmp_path) -> None:
    from datetime import UTC, datetime, timedelta

    import cv2

    from ai_cam.sources.checkpoints import PatrolCheckpoint

    ref = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(ref, (110, 45), (160, 130), (255, 255, 255), -1)
    ref_path = tmp_path / "ref.jpg"
    cv2.imwrite(str(ref_path), ref)
    stale_frame = np.roll(ref, shift=48, axis=1)
    stale_time = datetime.now(UTC) - timedelta(seconds=20)

    client = _StubPtzClient()
    patrol = PtzPatrolController(
        client=client,  # type: ignore[arg-type]
        device_id="dev",
        camera_name="test",
        timezone=ZoneInfo("UTC"),
        settle_seconds=0.5,
        checkpoints=[PatrolCheckpoint(name="Gate", reference_image=str(ref_path))],
        get_latest_frame=lambda: (stale_frame, stale_time),
    )
    await patrol._align_to_checkpoint(patrol.checkpoints[0])
    assert client.calls == []

    # Setting wake before _sleep_or_wake must wake immediately instead of sleeping
    import asyncio

    patrol.set_enabled(True)
    await asyncio.wait_for(patrol._sleep_or_wake(30.0), timeout=0.5)


