"""Automated PTZ patrol controller supporting custom entry checkpoints and visual drift fix."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from ..ezykam.client import EzykamClient
from ..recorder.schedule import is_in_schedule
from .checkpoints import PatrolCheckpoint, estimate_horizontal_shift

_LOGGER = logging.getLogger(__name__)


def build_sweep_sequence(stops: int) -> list[str]:
    """Build a balanced ping-pong pan sequence across *stops* generic positions."""
    n = max(2, stops)
    return (["RIGHT"] * (n - 1)) + (["LEFT"] * (n - 1))


def build_checkpoint_visit_order(count: int) -> list[int]:
    """Ping-pong index order (e.g. 0,1,2,1,0) to minimize motor travel."""
    if count <= 1:
        return [0] if count == 1 else []
    forward = list(range(count))
    backward = list(range(count - 2, 0, -1))
    return forward + backward


def checkpoint_tilt_offset(cp: PatrolCheckpoint) -> float:
    """Return signed vertical offset seconds (+UP / -DOWN relative to horizon)."""
    direction = (cp.tilt_direction or "").strip().upper()
    if direction == "UP":
        return abs(float(cp.tilt_seconds))
    if direction == "DOWN":
        return -abs(float(cp.tilt_seconds))
    return 0.0


class PtzPatrolController:
    """Sweeps either calibrated entry checkpoints or generic stops with suspect hold."""

    def __init__(
        self,
        *,
        client: EzykamClient,
        device_id: str,
        camera_name: str,
        timezone: ZoneInfo,
        enabled: bool = True,
        schedule_spec: str = "24x7",
        dwell_seconds: float = 60.0,
        step_seconds: float = 1.2,
        stops: int = 3,
        settle_seconds: float = 1.8,
        checkpoints: list[PatrolCheckpoint] | None = None,
        on_before_move: Callable[[float], None] | None = None,
        get_latest_frame: Callable[[], tuple[np.ndarray, datetime] | None] | None = None,
    ) -> None:
        self.client = client
        self.device_id = device_id
        self.camera_name = camera_name
        self.timezone = timezone
        self.enabled = enabled
        self.schedule_spec = schedule_spec
        self.dwell_seconds = max(10.0, dwell_seconds)
        self.step_seconds = max(0.3, min(5.0, step_seconds))
        self.stops = max(2, stops)
        self.settle_seconds = max(0.5, settle_seconds)
        self.checkpoints: list[PatrolCheckpoint] = list(checkpoints or [])
        self.on_before_move = on_before_move
        self.get_latest_frame = get_latest_frame

        self._sequence = build_sweep_sequence(self.stops)
        self._visit_order = build_checkpoint_visit_order(len(self.checkpoints))
        self._index = 0
        self._cp_pos = 0
        self._ref_cache: dict[str, np.ndarray] = {}
        self._motor = asyncio.Lock()
        self._hold_until: float = 0.0
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.moves_completed: int = 0
        self.drift_corrections: int = 0
        self.last_direction: str = ""
        self.last_error: str = ""

    @property
    def current_checkpoint(self) -> PatrolCheckpoint | None:
        if not self.checkpoints or not self._visit_order:
            return None
        idx = self._visit_order[self._cp_pos % len(self._visit_order)]
        return self.checkpoints[idx]

    def is_scheduled_now(self, now: datetime | None = None) -> bool:
        if not self.enabled:
            return False
        if self.checkpoints and len(self.checkpoints) <= 1:
            return False  # Single fixed checkpoint needs zero motor sweeps
        current = now or datetime.now(self.timezone)
        return is_in_schedule(self.schedule_spec, current)

    def notify_suspect_seen(self, hold_seconds: float = 60.0) -> None:
        self._hold_until = max(self._hold_until, time.monotonic() + max(5.0, hold_seconds))

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self._wake.set()

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(
            self._run(), name=f"patrol-{self.device_id[-6:]}"
        )

    async def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def _load_reference(self, path_str: str) -> np.ndarray | None:
        if not path_str:
            return None
        cached = self._ref_cache.get(path_str)
        if cached is not None:
            return cached
        p = Path(path_str)
        if not p.exists():
            return None
        img = cv2.imread(str(p))
        if img is not None:
            self._ref_cache[path_str] = img
        return img

    def _fresh_frame(self, max_age_seconds: float = 5.0) -> np.ndarray | None:
        latest = self.get_latest_frame() if self.get_latest_frame is not None else None
        if latest is None:
            return None
        frame, captured = latest
        if (datetime.now(captured.tzinfo) - captured).total_seconds() > max_age_seconds:
            return None
        return frame

    async def _align_to_checkpoint(self, cp: PatrolCheckpoint) -> None:
        if not cp.reference_image or self.get_latest_frame is None:
            return
        ref = self._load_reference(cp.reference_image)
        if ref is None:
            return
        await asyncio.sleep(self.settle_seconds)
        if not self.enabled or self._stop.is_set() or time.monotonic() < self._hold_until:
            return
        live_bgr = self._fresh_frame()
        if live_bgr is None:
            return
        dx_norm, conf = await asyncio.to_thread(estimate_horizontal_shift, ref, live_bgr)
        if conf < 0.45 or abs(dx_norm) < 0.08:
            return
        direction = "RIGHT" if dx_norm > 0 else "LEFT"
        nudge_sec = min(0.6, max(0.2, abs(dx_norm) * 2.5))
        if self.on_before_move is not None:
            self.on_before_move(nudge_sec + self.settle_seconds)
        await self.client.ptz_nudge(self.device_id, direction, duration_seconds=nudge_sec)
        self.drift_corrections += 1
        _LOGGER.info(
            "Aligned %s -> %s (%s %.2fs, dx=%.2f, conf=%.2f)",
            self.camera_name,
            cp.name,
            direction,
            nudge_sec,
            dx_norm,
            conf,
        )

    async def step_once(self) -> str:
        """Execute next sweep step (checkpoint-based if calibrated, else generic ping-pong)."""
        if len(self.checkpoints) >= 2:
            curr = self.current_checkpoint
            assert curr is not None
            next_pos = (self._cp_pos + 1) % len(self._visit_order)
            nxt = self.checkpoints[self._visit_order[next_pos]]
            pan_delta = nxt.offset_seconds - curr.offset_seconds
            tilt_curr = checkpoint_tilt_offset(curr)
            tilt_nxt = checkpoint_tilt_offset(nxt)
            tilt_delta = tilt_nxt - tilt_curr
            pan_dur = min(6.0, abs(pan_delta)) if abs(pan_delta) >= 0.15 else 0.0
            tilt_dur = min(4.0, abs(tilt_delta)) if abs(tilt_delta) >= 0.15 else 0.0

            if pan_dur > 0.0 or tilt_dur > 0.0:
                if self.on_before_move is not None:
                    self.on_before_move(pan_dur + tilt_dur + self.settle_seconds)
                actions: list[str] = []

                async def _do_pan() -> None:
                    if pan_dur <= 0.0:
                        return
                    pan_dir = "RIGHT" if pan_delta > 0 else "LEFT"
                    await self.client.ptz_nudge(
                        self.device_id, pan_dir, duration_seconds=pan_dur
                    )
                    actions.append(pan_dir)

                async def _do_tilt() -> None:
                    if tilt_dur <= 0.0:
                        return
                    tilt_dir = "UP" if tilt_delta > 0 else "DOWN"
                    await self.client.ptz_nudge(
                        self.device_id, tilt_dir, duration_seconds=tilt_dur
                    )
                    actions.append(tilt_dir)

                # When returning toward neutral horizon from a tilted view, tilt first.
                if abs(tilt_nxt) < abs(tilt_curr) and tilt_dur > 0.0:
                    await _do_tilt()
                    if pan_dur > 0.0:
                        await asyncio.sleep(0.25)
                    await _do_pan()
                else:
                    await _do_pan()
                    if pan_dur > 0.0 and tilt_dur > 0.0:
                        await asyncio.sleep(0.25)
                    await _do_tilt()

                self._cp_pos = next_pos
                self.moves_completed += 1
                self.last_direction = (
                    actions[0]
                    if len(actions) == 1 and tilt_dur == 0.0
                    else "+".join(actions)
                ) + f"->{nxt.name}"
                await self._align_to_checkpoint(nxt)
            else:
                self._cp_pos = next_pos
                self.last_direction = f"HOLD->{nxt.name}"
            self.last_error = ""
            return self.last_direction

        direction = self._sequence[self._index % len(self._sequence)]
        self._index = (self._index + 1) % len(self._sequence)
        if self.on_before_move is not None:
            self.on_before_move(self.step_seconds + self.settle_seconds)
        await self.client.ptz_nudge(
            self.device_id, direction, duration_seconds=self.step_seconds
        )
        self.moves_completed += 1
        self.last_direction = direction
        self.last_error = ""
        return direction

    async def _sleep_or_wake(self, timeout: float) -> None:
        try:
            await asyncio.wait_for(self._wake.wait(), timeout=timeout)
        except TimeoutError:
            pass
        finally:
            self._wake.clear()

    async def _run(self) -> None:
        initial_dwell = (
            self.checkpoints[0].dwell_seconds
            if self.checkpoints
            else self.dwell_seconds
        )
        await self._sleep_or_wake(min(15.0, initial_dwell))
        if (
            self.checkpoints
            and self.enabled
            and not self._stop.is_set()
            and self.get_latest_frame is not None
        ):
            try:
                async with self._motor:
                    if self.is_scheduled_now():
                        await self._align_to_checkpoint(self.checkpoints[0])
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Initial checkpoint align skipped: %s", exc)
            if len(self.checkpoints) >= 2 and initial_dwell > 15.0:
                await self._sleep_or_wake(initial_dwell - 15.0)

        while not self._stop.is_set():
            try:
                if not self.is_scheduled_now():
                    await self._sleep_or_wake(15.0)
                    continue

                now = time.monotonic()
                if now < self._hold_until:
                    await self._sleep_or_wake(min(10.0, self._hold_until - now))
                    continue

                async with self._motor:
                    if not self.is_scheduled_now() or time.monotonic() < self._hold_until:
                        continue
                    move_desc = await self.step_once()
                cp = self.current_checkpoint
                dwell = cp.dwell_seconds if cp is not None else self.dwell_seconds
                _LOGGER.info(
                    "Patrol swept %s %s (dwell %.0fs, step #%d)",
                    self.camera_name,
                    move_desc,
                    dwell,
                    self.moves_completed,
                )
                await self._sleep_or_wake(dwell)

            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
                _LOGGER.warning("Patrol step error on %s: %s", self.camera_name, exc)
                await self._sleep_or_wake(30.0)
