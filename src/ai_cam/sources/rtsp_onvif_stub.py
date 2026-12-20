"""Phase 2 placeholder for direct RTSP + ONVIF PTZ auto-rotate patrol.

Use this once the village router is bridged to your Oracle server (WireGuard VPN
or port forwarding) and ONVIF is enabled in the ezyKam+ app.
"""

from __future__ import annotations

import logging

from ..config import AppConfig
from .base import CameraRuntimeStatus

_LOGGER = logging.getLogger(__name__)


class RtspOnvifSource:
    """Stub for Phase 2 direct RTSP streaming + ONVIF PTZ patrol."""

    def __init__(self, *, config: AppConfig) -> None:
        self.config = config

    async def start(self) -> None:
        raise NotImplementedError(
            "Phase 2 (rtsp_onvif) requires a direct RTSP/ONVIF network path from Oracle to "
            "your village router (WireGuard VPN or public IP port forward). Set "
            "CAMERA_SOURCE=ezykam_cloud for Phase 1 remote cloud monitoring."
        )

    async def stop(self) -> None:
        return None

    def statuses(self) -> list[CameraRuntimeStatus]:
        return []
