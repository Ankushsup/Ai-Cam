"""Integration tests for MP4 segment recording and pre/post-event alert clip export."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import av
import numpy as np

from ai_cam.recorder.video_recorder import VideoRecorder


async def test_video_recorder_writes_playable_segments_and_clips(
    tmp_path: Path, blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    tz = ZoneInfo("Asia/Kolkata")
    rec_dir = tmp_path / "recordings"
    alert_dir = tmp_path / "alerts"

    recorder = VideoRecorder(
        camera_id="be123456",
        camera_name="Village Gate",
        recordings_dir=rec_dir,
        alerts_dir=alert_dir,
        timezone=tz,
        mode="24x7",
        segment_seconds=60,
        fps=10,
        pre_seconds=2,
    )
    recorder.start()
    try:
        # Push pre-event frames at ~10 fps
        for i in range(6):
            frame = blank_frame if i % 2 == 0 else person_frame
            recorder.push_frame(frame, now_dt=datetime(2026, 12, 20, 12, 0, i, tzinfo=tz))
            await asyncio.sleep(0.1)

        clip_task = asyncio.create_task(
            recorder.capture_clip(post_seconds=1, label="suspect", timeout=10.0)
        )
        await asyncio.sleep(0.05)

        # Push post-event frames spanning >= 1s after capture_clip started
        for j in range(12):
            await asyncio.sleep(0.1)
            recorder.push_frame(person_frame)

        clip_path = await clip_task
        assert clip_path.exists()
        assert clip_path.stat().st_size > 1000

        # Verify clip decodes cleanly with PyAV
        with av.open(str(clip_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            assert len(v_streams) == 1
            decoded = [f for f in container.decode(video=0)]
            assert len(decoded) >= 8
            assert (decoded[0].width, decoded[0].height) == (640, 360)
    finally:
        recorder.stop()

    mp4_segments = list(rec_dir.rglob("*.mp4"))
    assert len(mp4_segments) >= 1
    total_seg_frames = 0
    for seg in mp4_segments:
        with av.open(str(seg)) as container:
            total_seg_frames += sum(1 for _ in container.decode(video=0))
    assert total_seg_frames >= 14
    assert not list(rec_dir.rglob(".tmp_*"))
    assert not list(alert_dir.rglob(".tmp_*"))


async def test_video_recorder_same_second_clips_do_not_collide(
    tmp_path: Path, blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    tz = ZoneInfo("UTC")
    rec_dir = tmp_path / "recordings"
    alert_dir = tmp_path / "alerts"

    recorder = VideoRecorder(
        camera_id="cam123456",
        camera_name="Gate",
        recordings_dir=rec_dir,
        alerts_dir=alert_dir,
        timezone=tz,
        mode="event",
        fps=10,
        pre_seconds=1,
    )
    recorder.start()
    try:
        recorder.push_frame(blank_frame, now_dt=datetime(2026, 12, 28, 12, 0, 0, tzinfo=tz))
        t1 = asyncio.create_task(recorder.capture_clip(post_seconds=1, label="suspect"))
        t2 = asyncio.create_task(recorder.capture_clip(post_seconds=1, label="suspect"))
        await asyncio.sleep(0.1)
        for _ in range(12):
            await asyncio.sleep(0.1)
            recorder.push_frame(person_frame)

        p1, p2 = await asyncio.gather(t1, t2)
        assert p1 != p2
        assert p1.exists() and p2.exists()
    finally:
        recorder.stop()
