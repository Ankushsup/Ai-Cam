"""Disk retention and cleanup manager for recordings and alert clips."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

_LOGGER = logging.getLogger(__name__)

_MANAGED_EXTENSIONS = {".mp4", ".mkv", ".ts", ".jpg", ".jpeg", ".png"}


@dataclass(frozen=True, slots=True)
class StorageStats:
    total_bytes: int
    file_count: int

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024 ** 3)

    @property
    def total_mb(self) -> float:
        return self.total_bytes / (1024 ** 2)


class StorageManager:
    """Enforces age-based retention and max storage cap."""

    def __init__(
        self,
        *,
        directories: list[Path],
        max_storage_gb: float = 40.0,
        retention_days: int = 14,
    ) -> None:
        self.directories = directories
        self.max_storage_bytes = int(max(0.0001, max_storage_gb) * (1024 ** 3))
        self.retention_days = max(1, retention_days)

    def _iter_managed_files(self) -> list[tuple[Path, float, int]]:
        items: list[tuple[Path, float, int]] = []
        for root in self.directories:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() not in _MANAGED_EXTENSIONS:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                items.append((path, stat.st_mtime, stat.st_size))
        items.sort(key=lambda item: item[1])  # oldest first
        return items

    def stats(self) -> StorageStats:
        files = self._iter_managed_files()
        return StorageStats(
            total_bytes=sum(size for _, _, size in files),
            file_count=len(files),
        )

    def cleanup(self, *, now: datetime | None = None) -> int:
        """Remove expired files and trim oldest files if exceeding max_storage_bytes."""
        current = now or datetime.now(timezone.utc)
        cutoff_ts = (current - timedelta(days=self.retention_days)).timestamp()

        files = self._iter_managed_files()
        deleted = 0
        remaining: list[tuple[Path, float, int]] = []
        total_bytes = 0

        for path, mtime, size in files:
            if mtime < cutoff_ts:
                if self._unlink_quietly(path):
                    deleted += 1
                    continue
            remaining.append((path, mtime, size))
            total_bytes += size

        target_cap = int(self.max_storage_bytes * 0.90)
        if total_bytes > self.max_storage_bytes:
            for path, _mtime, size in remaining:
                if total_bytes <= target_cap:
                    break
                if self._unlink_quietly(path):
                    total_bytes -= size
                    deleted += 1

        self._prune_empty_dirs()
        if deleted:
            _LOGGER.info("Storage cleanup removed %d file(s)", deleted)
        return deleted

    @staticmethod
    def _unlink_quietly(path: Path) -> bool:
        try:
            path.unlink()
            return True
        except OSError as exc:
            _LOGGER.debug("Failed to delete %s: %s", path, exc)
            return False

    def _prune_empty_dirs(self) -> None:
        for root in self.directories:
            if not root.exists():
                continue
            for subdir in sorted(root.rglob("*"), reverse=True):
                if subdir.is_dir():
                    try:
                        subdir.rmdir()
                    except OSError:
                        pass
