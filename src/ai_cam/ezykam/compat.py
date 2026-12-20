"""Event-loop and DTLS compatibility shims.

Adapted from JerryInd/EzyKam-HA-integration (MIT License).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sys

_LOGGER = logging.getLogger(__name__)

_APPLIED = False
_IDENTITY_PATCHED = False
_CERT_WARNED = False


def use_compatible_event_loop() -> bool:
    """Install the Windows selector loop policy if it is needed."""
    global _APPLIED
    if _APPLIED:
        return False
    _APPLIED = True

    if sys.platform != "win32":
        return False

    selector_policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if selector_policy is None:
        return False

    current = asyncio.get_event_loop_policy()
    if isinstance(current, selector_policy):
        return False

    asyncio.set_event_loop_policy(selector_policy())
    return True


class _FingerprintOnlyCertificate:
    """Certificate stand-in exposing raw-DER fingerprint verification for aiortc."""

    __slots__ = ("_der",)

    def __init__(self, der: bytes) -> None:
        self._der = der

    def fingerprint(self, algorithm: object) -> bytes:
        name = getattr(algorithm, "name", None)
        if not name:
            name = str(algorithm)
        return hashlib.new(name.replace("-", ""), self._der).digest()

    def __repr__(self) -> str:
        return f"<FingerprintOnlyCertificate der={len(self._der)}B>"


def ensure_lenient_dtls_identity() -> bool:
    """Let aiortc validate cameras whose certificates strict DER parsers reject."""
    global _IDENTITY_PATCHED, _CERT_WARNED
    if _IDENTITY_PATCHED:
        return False

    try:
        from OpenSSL import crypto
        from OpenSSL.SSL import Connection
    except ImportError:
        _LOGGER.debug("pyOpenSSL unavailable; skipping DTLS identity fallback")
        return False

    original = Connection.get_peer_certificate

    def _patched(self, as_cryptography: bool = False):  # noqa: ANN001
        certificate = original(self, as_cryptography=False)
        if not as_cryptography:
            return certificate
        try:
            return certificate.to_cryptography()
        except Exception as exc:  # noqa: BLE001
            global _CERT_WARNED
            der = crypto.dump_certificate(crypto.FILETYPE_ASN1, certificate)
            if not _CERT_WARNED:
                _CERT_WARNED = True
                _LOGGER.warning(
                    "Peer presented a certificate rejected by cryptography (%s); "
                    "validating SDP fingerprint over raw DER instead.",
                    type(exc).__name__,
                )
            return _FingerprintOnlyCertificate(der)

    Connection.get_peer_certificate = _patched  # type: ignore[method-assign]
    _IDENTITY_PATCHED = True
    return True
