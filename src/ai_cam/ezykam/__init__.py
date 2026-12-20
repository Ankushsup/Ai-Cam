"""Pure-Python CP Plus Ezykam+ cloud protocol package."""

from __future__ import annotations

from .auth import DEFAULT_POLL_INTERVAL, QrLoginFlow, load_session, login_with_qr, save_session
from .client import DEFAULT_BASE_URL, DEFAULT_CLOUD_TYPE, DEFAULT_REGION, EzykamClient
from .compat import ensure_lenient_dtls_identity, use_compatible_event_loop
from .discovery import DiscoveryResult, discover, discover_with_retry
from .errors import (
    EzykamApiError,
    EzykamAuthError,
    EzykamError,
    EzykamProtocolError,
    EzykamRateLimitError,
    EzykamTransportError,
    InvalidCredentialsError,
    QrLoginCancelledError,
    QrLoginError,
    QrLoginRejectedError,
    QrLoginTimeoutError,
    SessionExpiredError,
)
from .models import AuthSession, Camera, Home, QrChallenge, fingerprint
from .mqtt import EzykamMqttClient, extract_broker_host, user_topic
from .redact import REDACTED, mask, redact, redact_headers, redact_url
from .webrtc import PROFILE_MAIN, PROFILE_SUB, SessionRouter, StreamStats, WebRtcSession

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_CLOUD_TYPE",
    "DEFAULT_POLL_INTERVAL",
    "DEFAULT_REGION",
    "PROFILE_MAIN",
    "PROFILE_SUB",
    "REDACTED",
    "AuthSession",
    "Camera",
    "DiscoveryResult",
    "EzykamApiError",
    "EzykamAuthError",
    "EzykamClient",
    "EzykamError",
    "EzykamMqttClient",
    "EzykamProtocolError",
    "EzykamRateLimitError",
    "EzykamTransportError",
    "Home",
    "InvalidCredentialsError",
    "QrChallenge",
    "QrLoginCancelledError",
    "QrLoginError",
    "QrLoginFlow",
    "QrLoginRejectedError",
    "QrLoginTimeoutError",
    "SessionExpiredError",
    "SessionRouter",
    "StreamStats",
    "WebRtcSession",
    "discover",
    "discover_with_retry",
    "ensure_lenient_dtls_identity",
    "extract_broker_host",
    "fingerprint",
    "load_session",
    "login_with_qr",
    "mask",
    "redact",
    "redact_headers",
    "redact_url",
    "save_session",
    "use_compatible_event_loop",
    "user_topic",
]
