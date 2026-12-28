"""Tests for schedule windows and disk retention manager."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ai_cam.recorder.schedule import is_in_schedule
from ai_cam.recorder.storage import StorageManager


def test_overnight_and_multiwindow_schedules() -> None:
    tz = UTC
    assert is_in_schedule("24x7", datetime(2026, 12, 20, 14, 0, tzinfo=tz)) is True
    assert is_in_schedule("off", datetime(2026, 12, 20, 14, 0, tzinfo=tz)) is False

    # Overnight window 22:00 - 06:00
    assert is_in_schedule("22:00-06:00", datetime(2026, 12, 20, 23, 30, tzinfo=tz)) is True
    assert is_in_schedule("22:00-06:00", datetime(2026, 12, 21, 5, 59, tzinfo=tz)) is True
    assert is_in_schedule("22:00-06:00", datetime(2026, 12, 21, 6, 0, tzinfo=tz)) is False
    assert is_in_schedule("22:00-06:00", datetime(2026, 12, 21, 15, 0, tzinfo=tz)) is False

    # Multiple daytime windows
    spec = "08:00-10:00, 17:30-19:00"
    assert is_in_schedule(spec, datetime(2026, 12, 20, 9, 15, tzinfo=tz)) is True
    assert is_in_schedule(spec, datetime(2026, 12, 20, 12, 0, tzinfo=tz)) is False
    assert is_in_schedule(spec, datetime(2026, 12, 20, 18, 0, tzinfo=tz)) is True


def test_storage_cleanup_by_age_and_size(tmp_path: Path) -> None:
    rec_dir = tmp_path / "recordings"
    day_old = rec_dir / "2026-12-01"
    day_new = rec_dir / "2026-12-20"
    day_old.mkdir(parents=True)
    day_new.mkdir(parents=True)

    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    old_file = day_old / "old.mp4"
    old_file.write_bytes(b"x" * 1000)
    old_ts = (now - timedelta(days=20)).timestamp()
    os.utime(old_file, (old_ts, old_ts))

    mid_file = day_new / "mid.mp4"
    mid_file.write_bytes(b"y" * 700_000)
    mid_ts = (now - timedelta(hours=4)).timestamp()
    os.utime(mid_file, (mid_ts, mid_ts))

    fresh_file = day_new / "fresh.mp4"
    fresh_file.write_bytes(b"z" * 700_000)
    fresh_ts = (now - timedelta(minutes=10)).timestamp()
    os.utime(fresh_file, (fresh_ts, fresh_ts))

    # Active temporary file must never be deleted by cleanup
    active_tmp = day_old / ".tmp_rec_000000_001.mp4"
    active_tmp.write_bytes(b"t" * 5000)
    os.utime(active_tmp, (old_ts, old_ts))

    # Max storage 0.001 GB (~1.07 MB) -> old_file expires by age, mid_file evicted by cap
    mgr = StorageManager(
        directories=[rec_dir],
        max_storage_gb=1_000_000 / (1024 ** 3),
        retention_days=14,
    )
    deleted = mgr.cleanup(now=now)
    assert deleted == 2
    assert not old_file.exists()
    assert not mid_file.exists()
    assert fresh_file.exists()
    assert active_tmp.exists()
