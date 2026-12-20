"""Time-window schedule evaluation supporting overnight ranges."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time


@dataclass(frozen=True, slots=True)
class TimeWindow:
    start: time
    end: time

    def contains(self, current: time) -> bool:
        if self.start == self.end:
            return True
        if self.start < self.end:
            return self.start <= current < self.end
        # Overnight wraparound, e.g. 22:00 - 06:00
        return current >= self.start or current < self.end


def _parse_hhmm(raw: str) -> time:
    text = raw.strip()
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time: {raw!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Time out of range: {raw!r}")
    return time(hour=hour, minute=minute)


def parse_schedule(spec: str) -> list[TimeWindow]:
    """Parse ``'24x7'`` or comma-separated ``'HH:MM-HH:MM'`` windows."""
    clean = spec.strip().lower()
    if not clean or clean in {"off", "none", "never"}:
        return []
    if clean in {"24x7", "24/7", "always", "all"}:
        return [TimeWindow(time(0, 0), time(0, 0))]

    windows: list[TimeWindow] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" not in chunk:
            raise ValueError(f"Expected HH:MM-HH:MM in schedule, got {chunk!r}")
        start_s, end_s = chunk.split("-", 1)
        windows.append(TimeWindow(_parse_hhmm(start_s), _parse_hhmm(end_s)))
    return windows


def is_in_schedule(spec: str, now: datetime) -> bool:
    """Return True if *now* falls inside any configured window in *spec*."""
    windows = parse_schedule(spec)
    if not windows:
        return False
    current_t = now.time().replace(second=0, microsecond=0)
    return any(w.contains(current_t) for w in windows)
