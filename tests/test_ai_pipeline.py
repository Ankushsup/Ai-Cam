"""Tests for MotionDetector, SurveillancePipeline confirmation/cooldown, and Gemini parser."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from ai_cam.ai.detector import Detection
from ai_cam.ai.motion import MotionDetector
from ai_cam.ai.pipeline import SurveillancePipeline, SuspectAlert
from ai_cam.ai.vision import _parse_gemini_response


class _StubDetector:
    name = "stub-yolo"

    def __init__(self, should_detect: bool = True) -> None:
        self.should_detect = should_detect
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        self.calls += 1
        if not self.should_detect:
            return []
        return [Detection(label="person", confidence=0.89, bbox=(220, 70, 370, 290))]


def test_motion_detector_flags_sudden_person(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    md = MotionDetector(sensitivity=20.0, min_area_ratio=0.01)
    # Warm up background with static frames
    for _ in range(3):
        res = md.update(blank_frame)
        assert res.has_motion is False

    res_moved = md.update(person_frame)
    assert res_moved.has_motion is True
    assert res_moved.motion_ratio > 0.01
    assert len(res_moved.boxes) >= 1


async def test_pipeline_confirms_and_applies_cooldown(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    detector = _StubDetector(should_detect=True)
    md = MotionDetector(sensitivity=20.0, min_area_ratio=0.01)
    md.update(blank_frame)

    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Gate",
        detector=detector,
        motion_detector=md,
        timezone=ZoneInfo("Asia/Kolkata"),
        schedule_spec="24x7",
        enabled=True,
        check_interval_seconds=0.5,
        heartbeat_seconds=10.0,
        confirm_frames=2,
        confirm_window_seconds=5.0,
        cooldown_seconds=60.0,
        on_alert=on_alert,
    )

    # First motion detection -> confirms 1/2 (no alert yet)
    assert await pipeline.process_frame(person_frame, now_monotonic=10.0) is None
    assert len(alerts) == 0

    # Second motion detection -> confirms 2/2 -> fires alert!
    alert = await pipeline.process_frame(blank_frame, now_monotonic=11.0)
    assert alert is not None
    assert len(alerts) == 1
    assert alerts[0].detector_backend == "stub-yolo"
    assert len(alerts[0].annotated_jpeg) > 500

    # Inside cooldown -> suppressed even with motion
    assert await pipeline.process_frame(person_frame, now_monotonic=20.0) is None
    assert len(alerts) == 1

    # After cooldown -> fires again after 2 confirmations
    assert await pipeline.process_frame(blank_frame, now_monotonic=80.0) is None
    assert await pipeline.process_frame(person_frame, now_monotonic=81.0) is not None
    assert len(alerts) == 2


async def test_pipeline_skips_when_disarmed(person_frame: np.ndarray) -> None:
    detector = _StubDetector()
    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Gate",
        detector=detector,
        motion_detector=MotionDetector(),
        timezone=ZoneInfo("Asia/Kolkata"),
        enabled=False,
    )
    assert pipeline.is_armed(datetime(2026, 12, 20, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))) is False
    assert await pipeline.process_frame(person_frame, now_monotonic=10.0) is None
    assert detector.calls == 0


def test_parse_gemini_json_handles_fences() -> None:
    raw = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": '```json\n{"person_visible": true, "suspicious": true, "summary": "Man standing near gate with flashlight."}\n```'
                        }
                    ]
                }
            }
        ]
    }
    verdict = _parse_gemini_response(raw)
    assert verdict.person_visible is True
    assert verdict.suspicious is True
    assert "flashlight" in verdict.summary


async def test_pipeline_motion_backend_skips_idle_heartbeat(blank_frame: np.ndarray) -> None:
    from ai_cam.ai.detector import MotionOnlyDetector

    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Gate",
        detector=MotionOnlyDetector(),
        motion_detector=MotionDetector(sensitivity=20.0, min_area_ratio=0.01),
        timezone=ZoneInfo("Asia/Kolkata"),
        schedule_spec="24x7",
        enabled=True,
        check_interval_seconds=0.1,
        heartbeat_seconds=1.0,
        confirm_frames=1,
    )
    assert await pipeline.process_frame(blank_frame, now_monotonic=1.0) is None
    assert await pipeline.process_frame(blank_frame, now_monotonic=5.0) is None
    assert pipeline.total_ai_runs == 0


async def test_gemini_vision_uses_header_not_query_param() -> None:
    from ai_cam.ai.vision import GeminiVisionVerifier

    captured: list[tuple[str, dict[str, str]]] = []

    class _FakeResp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"person_visible": true, "suspicious": false, "summary": "Owner at gate."}'
                                }
                            ]
                        }
                    }
                ]
            }

    class _FakeSession:
        closed = False

        def post(self, url: str, *, json=None, headers=None):
            captured.append((url, dict(headers or {})))
            return _FakeResp()

    verifier = GeminiVisionVerifier(
        api_key="super_secret_gemini_key",
        session=_FakeSession(),  # type: ignore[arg-type]
    )
    verdict = await verifier.analyze(b"jpegbytes")
    assert verdict.person_visible is True
    assert verdict.suspicious is False
    assert len(captured) == 1
    url, headers = captured[0]
    assert "super_secret_gemini_key" not in url
    assert "key=" not in url
    assert headers["x-goog-api-key"] == "super_secret_gemini_key"


async def test_pipeline_aborts_if_suppressed_or_disarmed_mid_flight(
    person_frame: np.ndarray,
) -> None:
    from ai_cam.ai.vision import VisionVerdict

    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _SuppressDuringDetect:
        name = "stub-yolo"

        def __init__(self) -> None:
            self.pipeline: SurveillancePipeline | None = None

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            assert self.pipeline is not None
            self.pipeline.suppress_for_ptz(5.0, now_monotonic=10.0)
            return [Detection(label="person", confidence=0.95, bbox=(10, 10, 100, 200))]

    det = _SuppressDuringDetect()
    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Gate",
        detector=det,
        motion_detector=MotionDetector(),
        timezone=ZoneInfo("UTC"),
        confirm_frames=1,
        on_alert=on_alert,
    )
    det.pipeline = pipeline
    assert await pipeline.process_frame(person_frame, now_monotonic=11.0) is None
    assert alerts == []

    # Now test disabling during async Gemini vision gating
    class _DisarmVerifier:
        async def analyze(self, _raw_jpeg: bytes) -> VisionVerdict:
            pipeline2.enabled = False
            return VisionVerdict(person_visible=True, suspicious=True, summary="Person")

    pipeline2 = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Gate",
        detector=_StubDetector(should_detect=True),
        motion_detector=MotionDetector(),
        timezone=ZoneInfo("UTC"),
        confirm_frames=1,
        vision_verifier=_DisarmVerifier(),  # type: ignore[arg-type]
        vision_gate_alerts=True,
        on_alert=on_alert,
    )
    assert await pipeline2.process_frame(person_frame, now_monotonic=20.0) is None
    assert alerts == []


async def test_motion_detector_thread_safe_under_concurrent_calls(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    import asyncio

    from ai_cam.ai.detector import MotionOnlyDetector

    detector = MotionOnlyDetector()
    detector.detect(blank_frame)
    results = await asyncio.gather(
        *(asyncio.to_thread(detector.detect, person_frame) for _ in range(8))
    )
    assert len(results) == 8
