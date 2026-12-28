"""Optional Stage-2 Vision LLM verification using Gemini REST API."""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass

import aiohttp

_LOGGER = logging.getLogger(__name__)

_PROMPT = (
    "You are a home CCTV security assistant reviewing a camera snapshot. "
    "Your #1 priority is never missing a real human being (even in dark IR, "
    "blurry, distant, crouching, or partially hidden views). "
    "Set person_visible=true if ANY real human is visible or if uncertain. "
    "Only set person_visible=false when clearly non-human (such as hanging "
    "clothes/laundry on a line, rack, or chair, furniture, animals, shadows, "
    "insects, or tree movement). "
    "Also set suspicious=true for risky activity (lurking near gate/door, "
    "odd hours, climbing, carrying tools/bags) or false for routine daytime activity. "
    "Reply strictly with JSON: "
    '{"person_visible": true/false, "suspicious": true/false, "summary": "concise 1-2 sentence description"}'
)


@dataclass(frozen=True, slots=True)
class VisionVerdict:
    person_visible: bool
    suspicious: bool
    summary: str
    raw_error: str = ""


class GeminiVisionVerifier:
    """Async REST client for Gemini Vision verification."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        session: aiohttp.ClientSession | None = None,
        timeout_seconds: float = 12.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._session = session
        self._owns_session = session is None
        self.timeout_seconds = timeout_seconds

    async def close(self) -> None:
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        return self._session

    async def analyze(self, image_jpeg: bytes) -> VisionVerdict:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": _PROMPT},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": base64.b64encode(image_jpeg).decode("ascii"),
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
            },
        }
        session = self._get_session()
        try:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    _LOGGER.warning("Gemini API returned HTTP %s: %s", resp.status, body[:200])
                    return VisionVerdict(
                        person_visible=True,
                        suspicious=True,
                        summary="AI description unavailable (API error).",
                        raw_error=f"HTTP {resp.status}",
                    )
                data = await resp.json()
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Gemini Vision call failed: %s", type(exc).__name__)
            return VisionVerdict(
                person_visible=True,
                suspicious=True,
                summary="AI description unavailable (network timeout).",
                raw_error=type(exc).__name__,
            )

        return _parse_gemini_response(data)


def _coerce_bool(value: object, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes"}:
            return True
        if norm in {"false", "0", "no"}:
            return False
    return default if value is None else bool(value)


def _parse_gemini_response(data: dict) -> VisionVerdict:
    try:
        candidates = data.get("candidates") or []
        parts = candidates[0]["content"]["parts"]
        text = "".join(
            str(p.get("text") or "") for p in parts if not p.get("thought")
        ).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        parsed = json.loads(text)
        return VisionVerdict(
            person_visible=_coerce_bool(parsed.get("person_visible"), default=True),
            suspicious=_coerce_bool(parsed.get("suspicious"), default=True),
            summary=str(parsed.get("summary") or "Person detected.").strip(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOGGER.debug("Could not parse Gemini JSON (%s); treating as suspicious", exc)
        return VisionVerdict(
            person_visible=True,
            suspicious=True,
            summary="Person detected by local AI.",
            raw_error=type(exc).__name__,
        )
