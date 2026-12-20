"""Shared constants for the Ezykam cloud protocol adapter.

Adapted from JerryInd/EzyKam-HA-integration (MIT License).
"""

from __future__ import annotations

DOMAIN = "ezykam"
NAME = "CP Plus Ezykam"

STREAM_PROFILE_MAIN = "main"
STREAM_PROFILE_SUB = "sub"
STREAM_PROFILES: list[str] = [STREAM_PROFILE_MAIN, STREAM_PROFILE_SUB]

MAIN_STREAM_RESOLUTION = (1920, 1080)
SUB_STREAM_RESOLUTION = (640, 360)

#: Measured EzyKam web portal cookie lifetime (~3 days).
SESSION_LIFETIME_DAYS = 3.0
SESSION_WARN_AGE_HOURS = 60.0
