"""Structured redaction of secrets for logging and diagnostics.

Adapted from JerryInd/EzyKam-HA-integration (MIT License).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REDACTED = "<redacted>"

SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "auth",
        "authorization",
        "cookie",
        "setcookie",
        "sid",
        "ssid",
        "ssid2",
        "csrf",
        "csrftoken",
        "localkey",
        "localid",
        "key",
        "apikey",
        "privatekey",
        "secretkey",
        "securekey",
        "msid",
        "clientsecret",
        "credential",
        "credentials",
        "signature",
        "sign",
        "ticket",
        "sessionid",
        "username",
        "turnusername",
        "turnpassword",
        "uid",
        "clientid",
        "useraccount",
        "account",
        "phonenumber",
        "mobile",
        "email",
    }
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(password|passwd|pwd|secret|credential|signature|token|apikey|accesskey|"
    r"refreshkey|privatekey|localkey|authkey|csrf|sessionid|turnpassword)",
    re.IGNORECASE,
)

_PARTIAL_CONTAINER_KEYS = frozenset(
    {
        "ices",
        "iceserver",
        "iceservers",
        "turn",
        "turnservers",
        "stun",
        "stunservers",
        "rtcservers",
    }
)

_PARTIAL_CONTAINER_KEEP = frozenset({"urls", "url", "ttl", "credentialtype"})

SENSITIVE_HEADERS = frozenset(
    {
        "cookie",
        "set-cookie",
        "authorization",
        "proxy-authorization",
        "s-sid",
        "csrf-token",
        "x-auth-token",
        "x-api-key",
    }
)


def _normalise_key(key: Any) -> str:
    return str(key).lower().replace("-", "").replace("_", "")


def is_sensitive_key(key: Any) -> bool:
    normalised = _normalise_key(key)
    if normalised in SENSITIVE_KEYS:
        return True
    return bool(_SENSITIVE_KEY_PATTERN.search(normalised))


def mask(value: Any) -> str:
    if value is None:
        return "<none>"
    if isinstance(value, (bytes, bytearray)):
        return f"<redacted len={len(value)}>"
    text = str(value)
    return f"<redacted len={len(text)}>"


def redact(data: Any, *, _depth: int = 0) -> Any:
    if _depth > 12:
        return "<max-depth>"

    if isinstance(data, Mapping):
        out: dict[str, Any] = {}
        for key, value in data.items():
            name = str(key)
            if is_sensitive_key(name):
                out[name] = mask(value)
            elif _normalise_key(name) in _PARTIAL_CONTAINER_KEYS:
                out[name] = _redact_container(value, _depth + 1)
            else:
                out[name] = redact(value, _depth=_depth + 1)
        return out

    if isinstance(data, (list, tuple)):
        return [redact(item, _depth=_depth + 1) for item in data]

    if isinstance(data, str):
        if data.startswith(("http://", "https://")):
            return redact_url(data)
        return data

    if isinstance(data, (int, float, bool)) or data is None:
        return data

    return f"<{type(data).__name__}>"


def _redact_container(value: Any, depth: int) -> Any:
    if isinstance(value, Mapping):
        kept = {
            str(k): redact(v, _depth=depth)
            for k, v in value.items()
            if _normalise_key(k) in _PARTIAL_CONTAINER_KEEP
        }
        dropped = [str(k) for k in value if _normalise_key(k) not in _PARTIAL_CONTAINER_KEEP]
        if dropped:
            kept["_dropped_sensitive_fields"] = dropped
        return kept
    if isinstance(value, (list, tuple)):
        return [_redact_container(item, depth + 1) for item in value]
    return redact(value, _depth=depth)


def redact_headers(headers: Mapping[str, Any] | None) -> dict[str, str]:
    if not headers:
        return {}
    out: dict[str, str] = {}
    for key, value in headers.items():
        if str(key).lower() in SENSITIVE_HEADERS or is_sensitive_key(key):
            out[str(key)] = mask(value)
        else:
            out[str(key)] = str(value)
    return out


def redact_url(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unparseable-url>"
    if not parts.query:
        return url
    pairs = [
        (k, mask(v) if is_sensitive_key(k) else v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(pairs), parts.fragment)
    )
