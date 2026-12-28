"""Asynchronous HTTP client for the Ezykam cloud API.

Adapted from JerryInd/EzyKam-HA-integration (MIT License).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets
import time
from collections.abc import Mapping
from typing import Any, Self

import aiohttp
from yarl import URL

from .errors import (
    EzykamApiError,
    EzykamProtocolError,
    EzykamRateLimitError,
    EzykamTransportError,
    InvalidCredentialsError,
    SessionExpiredError,
)
from .models import (
    COOKIE_CSRF_TOKEN,
    COOKIE_SESSION_ID,
    HEADER_CSRF_TOKEN,
    HEADER_SESSION_ID,
    SESSION_LOST_CODES,
    AuthSession,
    QrChallenge,
    fingerprint,
)
from .redact import mask, redact_url

_LOGGER = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://web.ezykam.com"
DEFAULT_REGION = "EU"
DEFAULT_CLOUD_TYPE = "cpplus"

QR_LOGIN_URL_SCHEME = "tuyaSmart--qrLogin"

_REQUEST_TIMEOUT_TOTAL = 25.0
_REQUEST_TIMEOUT_CONNECT = 10.0


def _describe_set_cookies(response: aiohttp.ClientResponse) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        raw_headers = response.headers.getall("Set-Cookie", [])
    except (AttributeError, KeyError):
        return out
    for raw in raw_headers:
        parts = [p.strip() for p in raw.split(";")]
        name, _, _value = parts[0].partition("=")
        entry: dict[str, Any] = {"name": name.strip(), "value": mask(_value)}
        for attr in parts[1:]:
            key, _, value = attr.partition("=")
            key = key.strip().lower()
            if not key:
                continue
            if key in {"domain", "path", "expires", "max-age", "samesite"}:
                entry[key] = value.strip()
            else:
                entry[key] = True
        out.append(entry)
    return out


def _issued_cookies(response: aiohttp.ClientResponse) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        raw_headers = response.headers.getall("Set-Cookie", [])
    except (AttributeError, KeyError):
        return out
    for raw in raw_headers:
        first = raw.split(";", 1)[0]
        name, sep, value = first.partition("=")
        if not sep:
            continue
        name = name.strip()
        if name:
            out[name] = value.strip()
    return out


class EzykamClient:
    """One authenticated connection to the Ezykam cloud."""

    def __init__(
        self,
        *,
        session: aiohttp.ClientSession | None = None,
        auth: AuthSession | None = None,
        base_url: str = DEFAULT_BASE_URL,
        region: str = DEFAULT_REGION,
        cloud_type: str = DEFAULT_CLOUD_TYPE,
        owns_session: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.region = region
        self.cloud_type = cloud_type
        self.auth = auth or AuthSession(region=region, cloud_type=cloud_type)

        if session is None:
            timeout = aiohttp.ClientTimeout(
                total=_REQUEST_TIMEOUT_TOTAL, connect=_REQUEST_TIMEOUT_CONNECT
            )
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        else:
            self._session = session
            self._owns_session = bool(owns_session)

        if self.auth.is_complete:
            self._seed_cookies()

        self.last_set_cookies: list[dict[str, Any]] = []

    @property
    def is_authenticated(self) -> bool:
        return self.auth.is_complete

    async def close(self) -> None:
        if self._owns_session and not self._session.closed:
            await self._session.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _seed_cookies(self) -> None:
        cookies: dict[str, str] = {}
        if self.auth.sid:
            cookies[COOKIE_SESSION_ID] = self.auth.sid
        if self.auth.csrf_token:
            cookies[COOKIE_CSRF_TOKEN] = self.auth.csrf_token
        if not cookies:
            return

        response_url = URL(self.base_url)
        self._session.cookie_jar.update_cookies(cookies, response_url=response_url)

        jar = self._session.cookie_jar.filter_cookies(response_url)
        for name, expected in cookies.items():
            if name not in jar:
                continue
            rendered = jar[name].OutputString()
            if rendered != f"{name}={expected}":
                _LOGGER.warning(
                    "Cookie %s would be sent re-encoded; relying on header only",
                    name,
                )
                self._session.cookie_jar.clear(
                    lambda morsel: morsel.key in cookies
                )
                return

    def _build_headers(self, *, auth: bool, cloud_type: str | None = None) -> dict[str, str]:
        cpplus_region = (self.auth.region_code_cpplus or self.region) if auth else ""
        public_region = self.auth.region_code_public if auth else ""
        headers: dict[str, str] = {
            "accept": "application/json, text/plain, */*",
            "content-type": "application/json; charset=utf-8",
            "origin": self.base_url,
            "referer": self.base_url + "/login",
            "x-requested-with": "XMLHttpRequest",
            "cache-control": "no-cache",
            "pragma": "no-cache",
            "cloud-type": cloud_type or self.cloud_type,
            "cpplus-region-code": cpplus_region,
            "public-region-code": public_region,
        }
        if auth:
            if self.auth.sid:
                headers[HEADER_SESSION_ID] = self.auth.sid
            if self.auth.csrf_token:
                headers[HEADER_CSRF_TOKEN] = self.auth.csrf_token
        return headers

    def _absorb_cookies(self, response: aiohttp.ClientResponse) -> None:
        issued = _issued_cookies(response)
        sid = issued.get(COOKIE_SESSION_ID)
        csrf = issued.get(COOKIE_CSRF_TOKEN)
        changed = False
        if sid and sid != self.auth.sid:
            self.auth.sid = sid
            changed = True
        if csrf and csrf != self.auth.csrf_token:
            self.auth.csrf_token = csrf
            changed = True
        if changed:
            _LOGGER.debug(
                "Session cookies updated: sid_fp=%s csrf_fp=%s",
                self.auth.sid_fingerprint,
                mask(self.auth.csrf_token),
            )

    async def request(
        self,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        auth: bool = True,
        method: str = "POST",
        cloud_type: str | None = None,
    ) -> Any:
        url = self.base_url + path
        headers = self._build_headers(auth=auth, cloud_type=cloud_type)
        started = time.monotonic()

        try:
            async with self._session.request(
                method,
                url,
                json=dict(payload) if payload is not None else None,
                headers=headers,
            ) as response:
                status = response.status
                raw = await response.text()
                self.last_set_cookies = _describe_set_cookies(response)
                self._absorb_cookies(response)
        except TimeoutError as exc:
            _LOGGER.debug("Timeout on %s", path)
            raise EzykamTransportError(f"Timeout calling {path}") from exc
        except aiohttp.ClientError as exc:
            _LOGGER.debug("Transport error on %s: %s", path, type(exc).__name__)
            raise EzykamTransportError(
                f"Transport failure calling {path}: {type(exc).__name__}"
            ) from exc

        elapsed_ms = (time.monotonic() - started) * 1000
        body = self._parse_body(raw, path=path, status=status)

        _LOGGER.debug(
            "ezykam %s %s -> %s in %.0fms (session=%s)",
            method,
            path,
            status,
            elapsed_ms,
            self.auth.sid_fingerprint,
        )

        error_code = body.get("errorCode") if body else None
        if status == 401 or error_code in SESSION_LOST_CODES:
            jar = self._session.cookie_jar.filter_cookies(URL(self.base_url))
            jar_sid = jar.get(HEADER_SESSION_ID)
            header_val = headers.get(HEADER_SESSION_ID, "")
            jar_val = jar_sid.value if jar_sid else None
            _LOGGER.warning(
                "Session rejected by %s (HTTP %s, code=%s); "
                "header s-sid fp=%s | jar s-sid fp=%s",
                path,
                status,
                error_code,
                fingerprint(header_val),
                fingerprint(jar_val),
            )

        return self._unwrap(body, path=path, status=status)

    @staticmethod
    def _parse_body(raw: str, *, path: str, status: int) -> dict[str, Any] | None:
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            _LOGGER.debug("Non-JSON body from %s (HTTP %s)", path, status)
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    @staticmethod
    def _unwrap(body: dict[str, Any] | None, *, path: str, status: int) -> Any:
        error_code = body.get("errorCode") if body else None

        if status == 401 or (error_code in SESSION_LOST_CODES):
            raise SessionExpiredError(
                f"Session rejected by {path} (HTTP {status}, code={error_code})",
                path=path,
                status=status,
                error_code=error_code,
            )

        if not (200 <= status < 300):
            if status == 429:
                raise EzykamRateLimitError(
                    f"Rate limited on {path}",
                    path=path,
                    status=status,
                    error_code=error_code,
                )
            raise EzykamApiError.from_envelope(
                path=path, status=status, error_code=error_code
            )

        if body is None:
            raise EzykamProtocolError(
                f"Expected JSON from {path} but got unparseable body (HTTP {status})"
            )

        if body.get("success") is not True:
            if error_code in SESSION_LOST_CODES:
                raise SessionExpiredError(
                    f"Session rejected by {path} (code={error_code})",
                    path=path,
                    status=status,
                    error_code=error_code,
                )
            if error_code in {
                "INVALID_PASSWORD",
                "USER_PASSWORD_ERROR",
                "ACCOUNT_PASSWORD_ERROR",
                "PASSWORD_ERROR",
            }:
                raise InvalidCredentialsError(
                    f"Credentials rejected by {path} (code={error_code})"
                )
            raise EzykamApiError.from_envelope(
                path=path, status=status, error_code=error_code
            )

        return body.get("result")

    async def config_info(self, domain: str = "web.ezykam.com") -> dict[str, Any]:
        result = await self.request(
            "/api/customized/config/info", {"domain": domain}, auth=False
        )
        return result or {}

    async def qrcode(self) -> QrChallenge:
        result = await self.request("/api/customized/qrcode", {}, auth=False)
        token = (result or {}).get("token")
        if not token:
            raise EzykamProtocolError("qrcode response did not contain a token")
        return QrChallenge.from_token(str(token), region=self.region)

    async def login_exchange(self, challenge: QrChallenge) -> bytes:
        payload = {"url": f"{QR_LOGIN_URL_SCHEME}?token={challenge.token}"}
        result = await self.request("/api/login/exchange", payload, auth=False)
        if not isinstance(result, str):
            raise EzykamProtocolError("login/exchange did not return an image data-URL")
        _, _, base64_part = result.partition(",")
        if not base64_part:
            raise EzykamProtocolError("login/exchange returned a malformed data-URL")
        try:
            return base64.b64decode(base64_part)
        except (ValueError, TypeError) as exc:
            raise EzykamProtocolError(
                "login/exchange returned undecodable image data"
            ) from exc

    async def login_poll(self, challenge: QrChallenge) -> Any:
        return await self.request(
            "/api/customized/login/poll", {"token": challenge.token}, auth=False
        )

    async def logout(self) -> Any:
        return await self.request("/api/customized/logout", {})

    async def app_info(self) -> Any:
        return await self.request("/api/customized/app/info", {})

    async def fetch_dev_id_prefix(self) -> str:
        result = await self.request("/api/customized/app/info", {})
        if isinstance(result, dict):
            prefix = str(result.get("devIdPrefix") or "")
            self.auth.dev_id_prefix = prefix
            return prefix
        return ""

    def cloud_type_for_device(self, device_id: str) -> str:
        prefix = self.auth.dev_id_prefix
        if not prefix or not device_id:
            return self.cloud_type
        return self.cloud_type if device_id.startswith(prefix) else "public"

    async def homes(self) -> list[Any]:
        result = await self.request("/api/customized/common/homeList", {})
        return list(result or [])

    async def home_devices(self, home_id: str) -> list[Any]:
        result = await self.request(
            "/api/customized/common/roomList", {"homeId": str(home_id)}
        )
        return list(result or [])

    async def shared_devices(self) -> list[Any]:
        result = await self.request("/api/customized/playback/shareList", {})
        return list(result or [])

    async def get_msid(self) -> Any:
        return await self.request("/api/hybrid/getMsid", {})

    async def rtc_config(self, device_id: str) -> Any:
        return await self.request(
            "/api/customized/rtc/config",
            {"devId": str(device_id), "clientTraceId": secrets.token_hex(16)},
            cloud_type=self.cloud_type_for_device(str(device_id)),
        )

    PTZ_DIRECTIONS = frozenset(
        {"UP", "RIGHT_UP", "RIGHT", "RIGHT_DOWN", "DOWN", "LEFT_DOWN", "LEFT", "LEFT_UP"}
    )

    async def ptz_control(self, device_id: str, direction: str) -> Any:
        """Start moving a PTZ camera via ``/api/customized/ptz/control``."""
        norm = direction.strip().upper()
        if norm not in self.PTZ_DIRECTIONS:
            raise ValueError(f"Unsupported PTZ direction: {direction!r}")
        return await self.request(
            "/api/customized/ptz/control",
            {"devId": str(device_id), "direction": norm},
            cloud_type=self.cloud_type_for_device(str(device_id)),
        )

    async def ptz_stop(self, device_id: str) -> Any:
        """Stop PTZ movement via ``/api/customized/ptz/stop``."""
        return await self.request(
            "/api/customized/ptz/stop",
            {"devId": str(device_id)},
            cloud_type=self.cloud_type_for_device(str(device_id)),
        )

    async def ptz_nudge(
        self, device_id: str, direction: str, duration_seconds: float = 1.0
    ) -> None:
        """Move PTZ for *duration_seconds* and guarantee ``ptz_stop`` runs."""
        dur = max(0.15, min(10.0, float(duration_seconds)))
        await self.ptz_control(device_id, direction)
        try:
            await asyncio.sleep(dur)
        finally:
            try:
                await asyncio.shield(self.ptz_stop(device_id))
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("ptz_stop failed for %s: %s", device_id, exc)

    def describe(self) -> dict[str, Any]:
        return {
            "base_url": redact_url(self.base_url),
            "region": self.region,
            "cloud_type": self.cloud_type,
            "authenticated": self.is_authenticated,
            "session": repr(self.auth),
        }
