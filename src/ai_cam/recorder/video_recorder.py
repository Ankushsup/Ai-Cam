"""24/7 / scheduled MP4 segment recorder and pre/post-event clip exporter."""

from __future__ import annotations

import asyncio
import logging
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

import av
import numpy as np

from .schedule import is_in_schedule

_LOGGER = logging.getLogger(__name__)


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return slug or "camera"


def _select_encoder() -> str:
    for candidate in ("libx264", "libopenh264", "mpeg4"):
        if candidate in av.codecs_available:
            return candidate
    return "mpeg4"


def write_mp4_frames(
    output_path: Path,
    frames: list[tuple[float, np.ndarray]],
    *,
    fps: int = 10,
) -> Path:
    """Encode a list of ``(monotonic_ts, frame_bgr)`` tuples into a faststart MP4."""
    if not frames:
        raise ValueError("Cannot write MP4 with zero frames")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_frame = frames[0][1]
    height, width = first_frame.shape[:2]
    # H.264 yuv420p requires even dimensions
    enc_w = width if width % 2 == 0 else max(2, width - 1)
    enc_h = height if height % 2 == 0 else max(2, height - 1)

    codec_name = _select_encoder()
    tmp_path = output_path.with_name(f".tmp_{output_path.name}")
    container_options = {"movflags": "+faststart"}
    container = av.open(str(tmp_path), mode="w", options=container_options)
    try:
        stream = container.add_stream(codec_name, rate=max(1, fps))
        ctx = stream.codec_context
        ctx.width = enc_w
        ctx.height = enc_h
        ctx.pix_fmt = "yuv420p"
        ctx.time_base = Fraction(1, 1000)
        stream.time_base = Fraction(1, 1000)
        if codec_name == "libx264":
            ctx.options = {"preset": "ultrafast", "crf": "26", "tune": "zerolatency"}

        start_ts = frames[0][0]
        last_pts = -1
        for ts, bgr in frames:
            if bgr.shape[1] != enc_w or bgr.shape[0] != enc_h:
                bgr = bgr[:enc_h, :enc_w]
            video_frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            pts = max(last_pts + 1, round((ts - start_ts) * 1000))
            last_pts = pts
            video_frame.pts = pts
            video_frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(video_frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
    except Exception:
        container.close()
        tmp_path.unlink(missing_ok=True)
        raise
    else:
        container.close()
        tmp_path.replace(output_path)

    return output_path


@dataclass(slots=True)
class _ActiveClipJob:
    output_path: Path
    deadline_monotonic: float
    frames: list[tuple[float, np.ndarray]]
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[Path]
    done: bool = False


@dataclass(slots=True)
class _QueuedFrame:
    ts: float
    captured_at: datetime
    frame_bgr: np.ndarray


class VideoRecorder:
    """Thread-backed segmented MP4 recorder with rolling pre-event ring buffer."""

    def __init__(
        self,
        *,
        camera_id: str,
        camera_name: str,
        recordings_dir: Path,
        alerts_dir: Path,
        timezone: ZoneInfo,
        mode: str = "24x7",
        schedule_spec: str = "22:00-06:00",
        segment_seconds: int = 300,
        fps: int = 10,
        pre_seconds: int = 5,
    ) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.slug = _sanitize_slug(f"{camera_name}_{camera_id[-6:]}" if camera_id else camera_name)
        self.recordings_dir = recordings_dir / self.slug
        self.alerts_dir = alerts_dir / self.slug
        self.timezone = timezone
        self._state_lock = threading.Lock()
        self._mode = mode  # 24x7 | schedule | event | off
        self.schedule_spec = schedule_spec
        self.segment_seconds = max(10, segment_seconds)
        self.fps = max(1, fps)
        self.pre_seconds = max(0, pre_seconds)

        ring_maxlen = max(15, self.pre_seconds * self.fps + 5)
        self._ring: deque[tuple[float, np.ndarray]] = deque(maxlen=ring_maxlen)
        self._ring_lock = threading.Lock()
        self._clip_jobs: list[_ActiveClipJob] = []
        self._clip_threads: set[threading.Thread] = set()
        self._file_seq: int = 0
        self._seg_seq: int = 0

        self._latest_frame: np.ndarray | None = None
        self._latest_frame_at: datetime | None = None

        self._queue: queue.Queue[_QueuedFrame | None] = queue.Queue(maxsize=120)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._container: av.container.OutputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._recording_active: bool = False
        self._seg_start_ts: float = 0.0
        self._seg_last_pts: int = -1
        self._seg_dims: tuple[int, int] | None = None
        self._last_seg_queued_ts: float = 0.0
        self._current_segment_path: Path | None = None
        self._current_tmp_path: Path | None = None
        self.segments_written: int = 0
        self.dropped_frames: int = 0

    @property
    def mode(self) -> str:
        with self._state_lock:
            return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        with self._state_lock:
            self._mode = value

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._writer_loop, name=f"rec-{self.slug}", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None:
            self._worker.join(timeout=10.0)
            self._worker = None
        self._finalize_pending_clips()
        with self._ring_lock:
            threads = list(self._clip_threads)
        for thread in threads:
            thread.join(timeout=10.0)

    def should_record_continuous(self, now: datetime) -> bool:
        mode = self.mode
        if mode == "24x7":
            return True
        if mode == "schedule":
            return is_in_schedule(self.schedule_spec, now)
        return False

    @property
    def is_recording_active(self) -> bool:
        with self._state_lock:
            return self._recording_active

    def get_latest_frame(self) -> tuple[np.ndarray, datetime] | None:
        with self._ring_lock:
            if self._latest_frame is None or self._latest_frame_at is None:
                return None
            return self._latest_frame.copy(), self._latest_frame_at

    def push_frame(self, frame_bgr: np.ndarray, *, now_dt: datetime | None = None, now_mono: float | None = None) -> None:
        """Accept a live BGR frame for snapshot buffer, clip jobs, and continuous recording."""
        ts = time.monotonic() if now_mono is None else now_mono
        captured = now_dt or datetime.now(self.timezone)

        completed_jobs: list[_ActiveClipJob] = []
        with self._ring_lock:
            self._latest_frame = frame_bgr
            self._latest_frame_at = captured
            self._ring.append((ts, frame_bgr))

            still_active: list[_ActiveClipJob] = []
            for job in self._clip_jobs:
                job.frames.append((ts, frame_bgr))
                if ts >= job.deadline_monotonic:
                    job.done = True
                    completed_jobs.append(job)
                else:
                    still_active.append(job)
            self._clip_jobs = still_active

        for job in completed_jobs:
            self._start_clip_thread(job)

        if self.should_record_continuous(captured):
            min_interval = 0.85 / float(self.fps)
            if self._last_seg_queued_ts == 0.0 or (ts - self._last_seg_queued_ts >= min_interval):
                self._last_seg_queued_ts = ts
                try:
                    self._queue.put_nowait(_QueuedFrame(ts=ts, captured_at=captured, frame_bgr=frame_bgr))
                except queue.Full:
                    self.dropped_frames += 1
        elif self.is_recording_active:
            # Signal segment closure when leaving scheduled window
            try:
                self._queue.put_nowait(_QueuedFrame(ts=ts, captured_at=captured, frame_bgr=np.empty((0, 0, 3), dtype=np.uint8)))
            except queue.Full:
                pass

    async def capture_clip(
        self,
        *,
        post_seconds: int = 5,
        label: str = "alert",
        timeout: float = 20.0,
    ) -> Path:
        """Capture a pre+post-event MP4 clip from the live stream."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Path] = loop.create_future()
        now_mono = time.monotonic()
        now_dt = datetime.now(self.timezone)
        stamp = now_dt.strftime("%Y%m%d_%H%M%S")

        with self._ring_lock:
            self._file_seq += 1
            out_path = (
                self.alerts_dir
                / now_dt.strftime("%Y-%m-%d")
                / f"{label}_{stamp}_{self._file_seq:03d}.mp4"
            )
            pre_frames = list(self._ring)
            if not pre_frames and self._latest_frame is not None:
                pre_frames = [(now_mono, self._latest_frame)]
            job = _ActiveClipJob(
                output_path=out_path,
                deadline_monotonic=now_mono + max(1, post_seconds),
                frames=pre_frames,
                loop=loop,
                future=future,
            )
            self._clip_jobs.append(job)

        return await asyncio.wait_for(future, timeout=timeout + post_seconds)

    def _start_clip_thread(self, job: _ActiveClipJob) -> None:
        def _runner() -> None:
            try:
                self._encode_clip_job(job)
            finally:
                with self._ring_lock:
                    self._clip_threads.discard(threading.current_thread())

        thread = threading.Thread(target=_runner, daemon=True)
        with self._ring_lock:
            self._clip_threads.add(thread)
        thread.start()

    def _encode_clip_job(self, job: _ActiveClipJob) -> None:
        try:
            path = write_mp4_frames(job.output_path, job.frames, fps=self.fps)
            job.loop.call_soon_threadsafe(self._resolve_future, job.future, path, None)
        except Exception as exc:  # noqa: BLE001
            job.loop.call_soon_threadsafe(self._resolve_future, job.future, None, exc)

    def _finalize_pending_clips(self) -> None:
        with self._ring_lock:
            jobs, self._clip_jobs = self._clip_jobs, []
        for job in jobs:
            if not job.done and job.frames:
                self._encode_clip_job(job)

    @staticmethod
    def _resolve_future(
        future: asyncio.Future[Path], result: Path | None, exc: Exception | None
    ) -> None:
        if future.done():
            return
        if exc is not None:
            future.set_exception(exc)
        elif result is not None:
            future.set_result(result)

    def _writer_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                if item.frame_bgr.size == 0 or not self.should_record_continuous(item.captured_at):
                    self._close_segment()
                    continue
                self._write_segment_frame(item)
        finally:
            self._close_segment()

    def _write_segment_frame(self, item: _QueuedFrame) -> None:
        bgr = item.frame_bgr
        h, w = bgr.shape[:2]
        enc_w = w if w % 2 == 0 else max(2, w - 1)
        enc_h = h if h % 2 == 0 else max(2, h - 1)

        rotate_due = (
            self._container is None
            or self._seg_dims != (enc_w, enc_h)
            or (item.ts - self._seg_start_ts >= self.segment_seconds)
        )
        if rotate_due:
            self._close_segment()
            self._open_segment(item.captured_at, item.ts, enc_w, enc_h)

        if self._container is None or self._stream is None:
            return

        if bgr.shape[1] != enc_w or bgr.shape[0] != enc_h:
            bgr = bgr[:enc_h, :enc_w]
        video_frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        pts = max(self._seg_last_pts + 1, round((item.ts - self._seg_start_ts) * 1000))
        self._seg_last_pts = pts
        video_frame.pts = pts
        video_frame.time_base = Fraction(1, 1000)

        for packet in self._stream.encode(video_frame):
            self._container.mux(packet)

    def _open_segment(self, captured_at: datetime, ts: float, width: int, height: int) -> None:
        day_dir = self.recordings_dir / captured_at.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        self._seg_seq += 1
        path = day_dir / f"rec_{captured_at.strftime('%H%M%S')}_{self._seg_seq:03d}.mp4"
        tmp_path = path.with_name(f".tmp_{path.name}")
        codec_name = _select_encoder()
        container = av.open(str(tmp_path), mode="w", options={"movflags": "+faststart"})
        stream = container.add_stream(codec_name, rate=self.fps)
        ctx = stream.codec_context
        ctx.width = width
        ctx.height = height
        ctx.pix_fmt = "yuv420p"
        ctx.time_base = Fraction(1, 1000)
        stream.time_base = Fraction(1, 1000)
        if codec_name == "libx264":
            ctx.options = {"preset": "ultrafast", "crf": "27", "tune": "zerolatency"}

        self._container = container
        self._stream = stream
        self._seg_start_ts = ts
        self._seg_last_pts = -1
        self._seg_dims = (width, height)
        self._current_segment_path = path
        self._current_tmp_path = tmp_path
        with self._state_lock:
            self._recording_active = True
        _LOGGER.info("Recording segment opened: %s", path)

    def _close_segment(self) -> None:
        if self._container is None:
            return
        try:
            if self._stream is not None:
                for packet in self._stream.encode():
                    self._container.mux(packet)
            self._container.close()
            if self._current_tmp_path is not None and self._current_segment_path is not None:
                self._current_tmp_path.replace(self._current_segment_path)
            self.segments_written += 1
            _LOGGER.debug("Recording segment closed: %s", self._current_segment_path)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Error finalizing segment %s: %s", self._current_segment_path, exc)
            if self._current_tmp_path is not None:
                self._current_tmp_path.unlink(missing_ok=True)
        finally:
            self._container = None
            self._stream = None
            self._seg_dims = None
            self._current_segment_path = None
            self._current_tmp_path = None
            with self._state_lock:
                self._recording_active = False
