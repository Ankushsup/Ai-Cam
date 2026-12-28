"""Value objects for Ezykam authentication, homes, and cameras.

Adapted from JerryInd/EzyKam-HA-integration (MIT License).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any

from .redact import mask, redact_url

COOKIE_SESSION_ID = "s-sid"
COOKIE_CSRF_TOKEN = "csrf-token"

HEADER_SESSION_ID = "s-sid"
HEADER_CSRF_TOKEN = "csrf-token"

SESSION_LOST_CODES = frozenset({"USER_SESSION_LOSS", "USER_SESSION_INVALID"})

_QR_TOKEN_RE = re.compile(
    r"^(?P<region>[A-Z]{2})"
    r"(?P<created>\d{13})"
    r"(?P<random>[A-Za-z0-9]{26})"
    r"(?P<expires>\d{13})"
    r"(?P<tail>\d{2})$"
)

DEFAULT_QR_TOKEN_TTL_MS = 300_000


def _utcnow() -> datetime:
    return datetime.now(UTC)


def fingerprint(value: str | None) -> str:
    if not value:
        return "<none>"
    return sha256(value.encode("utf-8")).hexdigest()[:12]


@dataclass(slots=True)
class AuthSession:
    """An established, authenticated cloud session."""

    sid: str = field(default="", repr=False)
    csrf_token: str = field(default="", repr=False)
    uid: str | None = field(default=None, repr=False)
    client_id: str | None = field(default=None, repr=False)
    region: str = "EU"
    cloud_type: str = "cpplus"
    acquired_at: datetime = field(default_factory=_utcnow)

    region_code_cpplus: str = ""
    region_code_public: str = ""
    mqtt_url_cpplus: str = ""
    mqtt_url_public: str = ""
    dev_id_prefix: str = ""

    @property
    def is_complete(self) -> bool:
        return bool(self.sid)

    @property
    def has_csrf(self) -> bool:
        return bool(self.csrf_token)

    @property
    def sid_fingerprint(self) -> str:
        return fingerprint(self.sid)

    @property
    def age_seconds(self) -> float:
        acquired = (
            self.acquired_at
            if self.acquired_at.tzinfo is not None
            else self.acquired_at.replace(tzinfo=UTC)
        )
        return (_utcnow() - acquired).total_seconds()

    @property
    def age_hours(self) -> float:
        return self.age_seconds / 3600.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sid": self.sid,
            "csrf_token": self.csrf_token,
            "uid": self.uid,
            "client_id": self.client_id,
            "region": self.region,
            "cloud_type": self.cloud_type,
            "acquired_at": self.acquired_at.isoformat(),
            "region_code_cpplus": self.region_code_cpplus,
            "region_code_public": self.region_code_public,
            "mqtt_url_cpplus": self.mqtt_url_cpplus,
            "mqtt_url_public": self.mqtt_url_public,
            "dev_id_prefix": self.dev_id_prefix,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuthSession:
        raw_acquired = data.get("acquired_at")
        acquired = _utcnow()
        if isinstance(raw_acquired, str):
            try:
                acquired = datetime.fromisoformat(raw_acquired)
                if acquired.tzinfo is None:
                    acquired = acquired.replace(tzinfo=UTC)
            except ValueError:
                acquired = _utcnow()
        return cls(
            sid=str(data.get("sid") or ""),
            csrf_token=str(data.get("csrf_token") or ""),
            uid=(str(data["uid"]) if data.get("uid") else None),
            client_id=(str(data["client_id"]) if data.get("client_id") else None),
            region=str(data.get("region") or "EU"),
            cloud_type=str(data.get("cloud_type") or "cpplus"),
            acquired_at=acquired,
            region_code_cpplus=str(data.get("region_code_cpplus") or ""),
            region_code_public=str(data.get("region_code_public") or ""),
            mqtt_url_cpplus=str(data.get("mqtt_url_cpplus") or ""),
            mqtt_url_public=str(data.get("mqtt_url_public") or ""),
            dev_id_prefix=str(data.get("dev_id_prefix") or ""),
        )

    def __repr__(self) -> str:
        return (
            "AuthSession("
            f"sid={mask(self.sid)}, "
            f"csrf_token={mask(self.csrf_token)}, "
            f"uid={mask(self.uid)}, "
            f"client_id={mask(self.client_id)}, "
            f"region={self.region!r}, "
            f"cloud_type={self.cloud_type!r}, "
            f"region_code_cpplus={self.region_code_cpplus!r}, "
            f"region_code_public={self.region_code_public!r}, "
            f"mqtt_url_cpplus={redact_url(self.mqtt_url_cpplus)!r}, "
            f"mqtt_url_public={redact_url(self.mqtt_url_public)!r}, "
            f"dev_id_prefix={self.dev_id_prefix!r}, "
            f"sid_fp={self.sid_fingerprint!r}"
            ")"
        )

    __str__ = __repr__


@dataclass(slots=True)
class QrChallenge:
    """A pending QR login, minted by ``/api/customized/qrcode``."""

    token: str = field(default="", repr=False)
    image_png: bytes = field(default=b"", repr=False)
    region: str = "EU"
    created_at: datetime = field(default_factory=_utcnow)
    expires_at: datetime | None = None

    @classmethod
    def from_token(cls, token: str, *, region: str = "EU") -> QrChallenge:
        created = _utcnow()
        expires: datetime | None = None
        match = _QR_TOKEN_RE.match(token)
        if match:
            created_ms = int(match.group("created"))
            expires_ms = int(match.group("expires"))
            created = datetime.fromtimestamp(created_ms / 1000, tz=UTC)
            expires = datetime.fromtimestamp(expires_ms / 1000, tz=UTC)
        if expires is None:
            expires = created + timedelta(milliseconds=DEFAULT_QR_TOKEN_TTL_MS)
        return cls(token=token, region=region, created_at=created, expires_at=expires)

    @property
    def ttl_seconds(self) -> float:
        if self.expires_at is None:
            return 0.0
        return max(0.0, (self.expires_at - _utcnow()).total_seconds())

    @property
    def is_expired(self) -> bool:
        return self.ttl_seconds <= 0.0

    @property
    def token_fingerprint(self) -> str:
        return fingerprint(self.token)

    def __repr__(self) -> str:
        return (
            "QrChallenge("
            f"token={mask(self.token)}, "
            f"image_bytes={len(self.image_png)}, "
            f"region={self.region!r}, "
            f"ttl_s={self.ttl_seconds:.0f}, "
            f"token_fp={self.token_fingerprint!r}"
            ")"
        )

    __str__ = __repr__


@dataclass(slots=True)
class Home:
    """An account home (group) as returned by ``customized/common/homeList``."""

    home_id: str
    name: str = ""
    record_id: str = ""
    owner_id: str = ""
    is_admin: bool = False

    @classmethod
    def from_payload(cls, payload: Any) -> Home | None:
        if not isinstance(payload, Mapping):
            return None
        home_id = payload.get("gid") or payload.get("groupId")
        if home_id is None:
            return None
        record_id = payload.get("id")
        return cls(
            home_id=str(home_id),
            name=str(payload.get("name") or ""),
            record_id=str(record_id) if record_id is not None else "",
            owner_id=str(payload.get("ownerId") or ""),
            is_admin=bool(payload.get("admin")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "home_id": self.home_id,
            "name": self.name,
            "record_id": self.record_id,
            "is_admin": self.is_admin,
        }


@dataclass(slots=True)
class Camera:
    """A normalised camera."""

    device_id: str
    name: str = ""
    online: bool = False
    home_id: str = ""
    home_name: str = ""
    product_id: str = ""
    owner_id: str = ""
    shared: bool = False
    icon_url: str = ""

    @property
    def unique_id(self) -> str:
        return self.device_id

    @classmethod
    def from_payload(
        cls, payload: Any, *, home: Home | None = None, shared: bool | None = None
    ) -> Camera | None:
        if not isinstance(payload, Mapping):
            return None
        device_id = payload.get("devId") or payload.get("deviceId")
        if not device_id:
            return None
        if shared is None:
            shared = "shareInfo" in payload
        return cls(
            device_id=str(device_id),
            name=str(payload.get("name") or payload.get("deviceName") or ""),
            online=bool(payload.get("cloudOnline", payload.get("online", False))),
            home_id=home.home_id if home else "",
            home_name=home.name if home else "",
            product_id=str(payload.get("productId") or ""),
            owner_id=str(payload.get("ownerId") or ""),
            shared=bool(shared),
            icon_url=str(payload.get("iconUrl") or ""),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "online": self.online,
            "home_id": self.home_id,
            "home_name": self.home_name,
            "product_id": self.product_id,
            "owner_id": self.owner_id,
            "shared": self.shared,
        }
