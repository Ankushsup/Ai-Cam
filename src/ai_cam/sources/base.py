"""Base interfaces for camera stream sources (Phase 1 Cloud and Phase 2 RTSP/ONVIF)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class CameraRuntimeStatus:
    camera_id: str
    camera_name: str
    online: bool
    streaming: bool
    width: int = 0
    height: int = 0
    frames_received: int = 0
    recording_active: bool = False
    recording_mode: str = "off"
    ai_armed: bool = False
    ai_backend: str = ""
    total_alerts: int = 0
    patrol_active: bool = False
    patrol_moves: int = 0
    current_checkpoint: str = ""
    last_error: str = ""


class CameraSource(Protocol):
    """Protocol implemented by Phase 1 EzykamCloudSource and Phase 2 RtspOnvifSource."""

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def statuses(self) -> list[CameraRuntimeStatus]: ...
