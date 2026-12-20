"""Exception hierarchy for the Ezykam cloud library.

Adapted from JerryInd/EzyKam-HA-integration (MIT License).
"""

from __future__ import annotations


class EzykamError(Exception):
    """Base class for every Ezykam cloud error."""


class EzykamTransportError(EzykamError):
    """The cloud could not be reached (DNS, TLS, timeout, connection reset)."""


class EzykamApiError(EzykamError):
    """The cloud answered with an error envelope or a non-2xx status."""

    def __init__(
        self,
        message: str,
        *,
        path: str | None = None,
        status: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.status = status
        self.error_code = error_code

    @classmethod
    def from_envelope(
        cls,
        *,
        path: str,
        status: int,
        error_code: str | None,
    ) -> EzykamApiError:
        code = error_code or "UNKNOWN"
        return cls(
            f"Ezykam API request failed: {path} -> HTTP {status}, code={code}",
            path=path,
            status=status,
            error_code=error_code,
        )


class EzykamRateLimitError(EzykamApiError):
    """The cloud throttled requests. Retryable after a backoff."""


class EzykamAuthError(EzykamError):
    """Base class for authentication and authorization failures."""


class SessionExpiredError(EzykamAuthError):
    """The stored session is no longer accepted by the cloud."""

    def __init__(
        self,
        message: str,
        *,
        path: str | None = None,
        status: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.status = status
        self.error_code = error_code


class InvalidCredentialsError(EzykamAuthError):
    """The cloud rejected supplied account credentials."""


class QrLoginError(EzykamError):
    """Base class for failures inside the QR login flow."""


class QrLoginTimeoutError(QrLoginError):
    """Nobody scanned the QR code before it expired."""


class QrLoginCancelledError(QrLoginError):
    """The login flow was cancelled by the caller."""


class QrLoginRejectedError(QrLoginError):
    """The scan completed but was refused by the cloud or the mobile app."""


class EzykamProtocolError(EzykamError):
    """The cloud returned an unrecognised payload shape."""
