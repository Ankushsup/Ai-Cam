"""QR-code login flow and secure session persistence for the Ezykam cloud.

Adapted from JerryInd/EzyKam-HA-integration (MIT License).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .client import EzykamClient
from .errors import (
    EzykamApiError,
    QrLoginCancelledError,
    QrLoginError,
    QrLoginRejectedError,
    QrLoginTimeoutError,
)
from .models import AuthSession, QrChallenge
from .redact import redact

_LOGGER = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL = 3.0
DEFAULT_LOGIN_TIMEOUT = 300.0

ProgressCallback = Callable[[str], Any]

_EXPIRED_CODES = frozenset(
    {
        "QRCODE_TIMEOUT",
        "QR_CODE_TIMEOUT",
        "QR_CODE_EXPIRED",
        "QRCODE_EXPIRED",
        "TOKEN_TIMEOUT",
        "TOKEN_EXPIRED",
        "QRCODE_INVALID",
        "QR_CODE_INVALID",
    }
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def save_session(path: Path, session: AuthSession) -> None:
    """Persist AuthSession to disk with owner-only permissions (0600)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    payload = json.dumps(session.to_dict(), indent=2)
    tmp_path.write_text(payload, encoding="utf-8")
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    tmp_path.replace(path)


def load_session(path: Path) -> AuthSession | None:
    """Load AuthSession from disk if it exists and is complete."""
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        session = AuthSession.from_dict(raw)
        return session if session.is_complete else None
    except (OSError, ValueError, TypeError) as exc:
        _LOGGER.warning("Could not load saved session %s: %s", path, exc)
        return None


class QrLoginFlow:
    """Drives one QR login from mint to an established AuthSession."""

    def __init__(
        self,
        client: EzykamClient,
        *,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self._client = client
        self._poll_interval = max(0.2, poll_interval)
        self._on_progress = on_progress
        self._cancel = asyncio.Event()
        self._challenge: QrChallenge | None = None
        self._initial_sid: str = ""
        self._qr_invalid = False

    @property
    def challenge(self) -> QrChallenge | None:
        return self._challenge

    def cancel(self) -> None:
        self._cancel.set()

    def _report(self, message: str) -> None:
        _LOGGER.debug("QR login: %s", message)
        if self._on_progress is not None:
            try:
                self._on_progress(message)
            except Exception:  # noqa: BLE001
                _LOGGER.debug("Progress callback raised", exc_info=True)

    async def start(self) -> QrChallenge:
        self._cancel.clear()
        self._qr_invalid = False
        self._initial_sid = self._client.auth.sid
        self._report("Requesting QR code")
        challenge = await self._client.qrcode()
        self._challenge = challenge

        self._report("Rendering QR code")
        try:
            challenge.image_png = await self._client.login_exchange(challenge)
        except Exception:
            _LOGGER.warning(
                "QR image rendering failed; token remains usable", exc_info=True
            )
        return challenge

    async def wait_for_approval(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float | None = None,
    ) -> AuthSession:
        challenge = self._challenge
        if challenge is None:
            raise QrLoginError("start() must be called before wait_for_approval()")

        interval = self._poll_interval if poll_interval is None else max(0.2, poll_interval)
        deadline = self._resolve_deadline(challenge, timeout)
        self._report("Waiting for ezyKam+ QR scan")

        while True:
            if self._cancel.is_set():
                raise QrLoginCancelledError("QR login cancelled by caller")

            remaining = (deadline - _utcnow()).total_seconds()
            if remaining <= 0:
                raise QrLoginTimeoutError("QR code expired before it was scanned")

            await self._poll_once()

            if self._qr_invalid:
                raise QrLoginTimeoutError("QR code is no longer valid")

            auth = self._client.auth
            if auth.is_complete and auth.sid != self._initial_sid:
                auth.acquired_at = _utcnow()
                self._report("Login approved")
                _LOGGER.info("QR login established (session=%s)", auth.sid_fingerprint)
                return auth

            if challenge.is_expired:
                raise QrLoginTimeoutError("QR code expired before it was scanned")

            sleep_for = min(interval, max(0.0, (deadline - _utcnow()).total_seconds()))
            if sleep_for <= 0:
                raise QrLoginTimeoutError("QR code expired before it was scanned")
            await asyncio.sleep(sleep_for)

    async def _poll_once(self) -> Any:
        challenge = self._challenge
        assert challenge is not None
        try:
            result = await self._client.login_poll(challenge)
        except EzykamApiError as exc:
            code = (exc.error_code or "").upper()
            if code in _EXPIRED_CODES:
                raise QrLoginTimeoutError(
                    f"QR code is no longer valid (code={exc.error_code})"
                ) from exc
            if "CANCEL" in code or "DENY" in code or "REFUSE" in code:
                raise QrLoginRejectedError(
                    f"QR login refused (code={exc.error_code})"
                ) from exc
            raise QrLoginError(f"QR polling failed (code={exc.error_code})") from exc

        _LOGGER.debug("QR poll payload: %s", redact(result))
        self._absorb_payload(result)
        return result

    def _absorb_payload(self, result: Any) -> None:
        if result is False:
            self._qr_invalid = True
            return
        if not isinstance(result, dict):
            return
        sid = result.get("sid")
        if not sid:
            return

        auth = self._client.auth
        if not auth.sid:
            auth.sid = str(sid)
            _LOGGER.warning("Using payload sid fallback (no s-sid cookie received)")

        uid = result.get("uid")
        if uid:
            auth.uid = str(uid)

        domain = result.get("domain")
        if isinstance(domain, dict):
            auth.mqtt_url_cpplus = str(domain.get("mobileMqttsUrl") or "")
            auth.region_code_cpplus = str(domain.get("regionCode") or "")

        public_session = result.get("publicSession")
        if isinstance(public_session, dict):
            public_domain = public_session.get("domain")
            if isinstance(public_domain, dict):
                auth.mqtt_url_public = str(public_domain.get("mobileMqttsUrl") or "")
                auth.region_code_public = str(public_domain.get("regionCode") or "")

    @staticmethod
    def _resolve_deadline(challenge: QrChallenge, timeout: float | None) -> datetime:
        if timeout is not None:
            return _utcnow() + timedelta(seconds=timeout)
        if challenge.expires_at is not None:
            return challenge.expires_at
        return _utcnow() + timedelta(seconds=DEFAULT_LOGIN_TIMEOUT)


async def login_with_qr(
    client: EzykamClient,
    *,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    timeout: float | None = None,
    on_progress: ProgressCallback | None = None,
    on_challenge: Callable[[QrChallenge], Awaitable[None] | None] | None = None,
) -> tuple[QrChallenge, AuthSession]:
    flow = QrLoginFlow(client, poll_interval=poll_interval, on_progress=on_progress)
    challenge = await flow.start()
    if on_challenge is not None:
        result = on_challenge(challenge)
        if asyncio.iscoroutine(result):
            await result
    session = await flow.wait_for_approval(timeout=timeout)
    return challenge, session
