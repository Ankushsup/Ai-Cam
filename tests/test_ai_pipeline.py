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


async def test_pipeline_suppresses_repeated_alarms_on_stationary_clothes(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _ClothesAndVisitorDetector:
        name = "yolo"

        def __init__(self) -> None:
            self.dets = [Detection("person", 0.72, (100, 100, 180, 260))]

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return list(self.dets)

    det = _ClothesAndVisitorDetector()
    md = MotionDetector(sensitivity=20.0, min_area_ratio=0.01)
    md.update(blank_frame)
    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Terrace",
        detector=det,
        motion_detector=md,
        timezone=ZoneInfo("UTC"),
        check_interval_seconds=0.5,
        heartbeat_seconds=8.0,
        confirm_frames=2,
        confirm_window_seconds=5.0,
        cooldown_seconds=60.0,
        stationary_suppress_seconds=25.0,
        on_alert=on_alert,
    )

    # First detection confirms and fires once
    assert await pipeline.process_frame(person_frame, now_monotonic=10.0) is None
    assert await pipeline.process_frame(blank_frame, now_monotonic=11.0) is not None
    assert len(alerts) == 1

    # Clothes stay continuously in frame with slight wind jitter across > cooldown -> no repeat alarms
    for ts, dx in [(20.0, 2), (30.0, -2), (40.0, 1), (50.0, 0), (60.0, 2), (75.0, -1), (85.0, 0)]:
        det.dets = [Detection("person", 0.72, (100 + dx, 100, 180 + dx, 260))]
        assert await pipeline.process_frame(blank_frame, now_monotonic=ts) is None
    assert len(alerts) == 1

    # Real visitor enters elsewhere -> alerts immediately while hanging clothes remain suppressed
    det.dets = [
        Detection("person", 0.72, (100, 100, 180, 260)),
        Detection("person", 0.90, (420, 80, 520, 310)),
    ]
    assert await pipeline.process_frame(person_frame, now_monotonic=86.0) is None
    visitor_alert = await pipeline.process_frame(blank_frame, now_monotonic=87.0)
    assert visitor_alert is not None
    assert len(alerts) == 2
    assert [d.bbox for d in visitor_alert.detections] == [(420, 80, 520, 310)]


async def test_pipeline_filters_low_conf_static_false_positives(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _StaticClothesDet:
        name = "yolo"

        def __init__(self, bbox: tuple[int, int, int, int], conf: float) -> None:
            self.bbox = bbox
            self.conf = conf

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return [Detection("person", self.conf, self.bbox)]

    # person_frame has motion around (240..360, 80..280); clothes sit at (10..90, 80..250)
    det = _StaticClothesDet((10, 80, 90, 250), conf=0.54)
    md = MotionDetector(sensitivity=20.0, min_area_ratio=0.01)
    md.update(blank_frame)

    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Terrace",
        detector=det,
        motion_detector=md,
        timezone=ZoneInfo("UTC"),
        check_interval_seconds=0.1,
        confirm_frames=1,
        static_confidence=0.62,
        on_alert=on_alert,
    )
    assert await pipeline.process_frame(person_frame, now_monotonic=1.0) is None
    assert alerts == []

    # Same confidence WITH overlapping motion DOES fire
    det.bbox = (240, 80, 360, 280)
    md.update(blank_frame)
    assert await pipeline.process_frame(person_frame, now_monotonic=2.0) is not None
    assert len(alerts) == 1


async def test_pipeline_gemini_rejection_cache_and_view_scoped_ignore(
    person_frame: np.ndarray,
) -> None:
    from ai_cam.ai.vision import _PROMPT, VisionVerdict

    assert "clothes" in _PROMPT.lower()

    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _StubDet:
        name = "yolo"

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return [Detection("person", 0.78, (100, 100, 180, 260))]

    gemini_calls = 0

    class _ClothesRejector:
        async def analyze(self, _raw_jpeg: bytes) -> VisionVerdict:
            nonlocal gemini_calls
            gemini_calls += 1
            return VisionVerdict(
                person_visible=False, suspicious=False, summary="Hanging shirts on clothesline."
            )

    current_view = "Clothesline"
    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Terrace",
        detector=_StubDet(),
        motion_detector=MotionDetector(),
        timezone=ZoneInfo("UTC"),
        check_interval_seconds=0.1,
        confirm_frames=1,
        get_view_key=lambda: current_view,
        vision_verifier=_ClothesRejector(),  # type: ignore[arg-type]
        vision_gate_alerts=True,
        gemini_reject_suppress_seconds=600.0,
        on_alert=on_alert,
    )

    assert await pipeline.process_frame(person_frame, now_monotonic=10.0) is None
    assert gemini_calls == 1
    # Next heartbeat check on same view hits ignore cache and does not call Gemini again
    assert await pipeline.process_frame(person_frame, now_monotonic=20.0) is None
    assert gemini_calls == 1

    # On a different checkpoint view, detection is NOT muted; once gated off, manual /ignore works
    pipeline.vision_gate_alerts = False
    current_view = "Gate"
    assert await pipeline.process_frame(person_frame, now_monotonic=30.0) is not None
    assert len(alerts) == 1
    assert pipeline.ignore_last_alert(ttl_seconds=3600.0, now_monotonic=31.0) == 1
    assert await pipeline.process_frame(person_frame, now_monotonic=100.0) is None
    assert len(alerts) == 1
    assert pipeline.clear_ignored_zones() >= 1


async def test_pipeline_allows_mid_confirmation_pause_and_high_conf_override(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _DynamicDet:
        name = "yolo"

        def __init__(self) -> None:
            self.dets = [Detection("person", 0.55, (240, 80, 360, 280))]

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return list(self.dets)

    det = _DynamicDet()
    md = MotionDetector(sensitivity=20.0, min_area_ratio=0.01)
    md.update(blank_frame)

    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Gate",
        detector=det,
        motion_detector=md,
        timezone=ZoneInfo("UTC"),
        check_interval_seconds=0.1,
        heartbeat_seconds=8.0,
        confirm_frames=2,
        confirm_window_seconds=5.0,
        cooldown_seconds=10.0,
        static_confidence=0.62,
        stationary_suppress_seconds=25.0,
        on_alert=on_alert,
    )

    # Frame 1 has overlapping motion (hit 1/2); frame 2 freezes still at same 0.55 conf -> still confirms!
    assert await pipeline.process_frame(person_frame, now_monotonic=10.0) is None
    md.update(person_frame)  # zero out motion before frame 2
    assert await pipeline.process_frame(person_frame, now_monotonic=11.0) is not None
    assert len(alerts) == 1

    # Low-confidence wind sway at same box stays suppressed after cooldown
    det.dets = [Detection("person", 0.65, (240, 80, 360, 280))]
    assert await pipeline.process_frame(blank_frame, now_monotonic=25.0) is None
    assert len(alerts) == 1

    # High-confidence moving person directly in front of anchored spot overrides anchor
    det.dets = [Detection("person", 0.90, (240, 80, 360, 280))]
    md.update(blank_frame)
    assert await pipeline.process_frame(person_frame, now_monotonic=26.0) is None
    md.update(blank_frame)
    assert await pipeline.process_frame(person_frame, now_monotonic=27.0) is not None
    assert len(alerts) == 2


def test_parse_gemini_handles_thought_parts_and_string_booleans() -> None:
    raw = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "thinking about laundry..."},
                        {
                            "text": '{"person_visible": "false", "suspicious": "false", "summary": "Hanging shirt."}'
                        },
                    ]
                }
            }
        ]
    }
    verdict = _parse_gemini_response(raw)
    assert verdict.person_visible is False
    assert verdict.suspicious is False
    assert verdict.summary == "Hanging shirt."


async def test_pipeline_alerts_when_human_visible_even_if_not_suspicious(
    person_frame: np.ndarray,
) -> None:
    from ai_cam.ai.vision import VisionVerdict

    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _CasualHumanVerifier:
        async def analyze(self, _raw_jpeg: bytes) -> VisionVerdict:
            return VisionVerdict(
                person_visible=True,
                suspicious=False,
                summary="Person walking through courtyard.",
            )

    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Gate",
        detector=_StubDetector(should_detect=True),
        motion_detector=MotionDetector(),
        timezone=ZoneInfo("UTC"),
        confirm_frames=1,
        vision_verifier=_CasualHumanVerifier(),  # type: ignore[arg-type]
        vision_gate_alerts=True,
        on_alert=on_alert,
    )

    alert = await pipeline.process_frame(person_frame, now_monotonic=20.0)
    assert alert is not None
    assert len(alerts) == 1
    assert alert.vision_verdict is not None
    assert "courtyard" in alert.vision_verdict.summary


async def test_pipeline_filters_tiny_distant_false_clothes_but_keeps_humans(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _DynamicDet:
        name = "yolo"

        def __init__(self) -> None:
            # Tiny distant rooftop cloth box observed in 640x360 alerts (~15x37px)
            self.dets = [Detection("person", 0.70, (454, 106, 470, 143))]

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return list(self.dets)

    det = _DynamicDet()
    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Terrace Camera",
        detector=det,
        motion_detector=MotionDetector(),
        timezone=ZoneInfo("UTC"),
        check_interval_seconds=0.1,
        heartbeat_seconds=0.5,
        confirm_frames=1,
        min_person_height_ratio=0.12,
        min_person_area_ratio=0.0032,
        on_alert=on_alert,
    )

    assert await pipeline.process_frame(blank_frame, now_monotonic=1.0) is None
    assert alerts == []

    # Real far-yard standing person (~22x48px -> 13.3% height) still alerts cleanly
    det.dets = [Detection("person", 0.70, (120, 200, 142, 248))]
    assert await pipeline.process_frame(blank_frame, now_monotonic=2.0) is not None
    assert len(alerts) == 1

    # Crouching person (~38px short but 40px wide -> area 0.66% >= 0.32%) also still alerts
    det.dets = [Detection("person", 0.70, (200, 210, 240, 248))]
    assert await pipeline.process_frame(blank_frame, now_monotonic=65.0) is not None
    assert len(alerts) == 2

    # High-confidence moving distant person overrides size filter
    det.dets = [Detection("person", 0.88, (250, 80, 265, 115))]
    assert await pipeline.process_frame(person_frame, now_monotonic=130.0) is not None
    assert len(alerts) == 3


async def test_pipeline_suppresses_still_pillar_and_preserves_anchor_across_patrol(
    blank_frame: np.ndarray, person_frame: np.ndarray
) -> None:
    alerts: list[SuspectAlert] = []

    async def on_alert(alert: SuspectAlert) -> None:
        alerts.append(alert)

    class _DynamicDet:
        name = "yolo"

        def __init__(self) -> None:
            # Stationary concrete terrace pillar (~30x74px) at 0.68 conf with zero motion
            self.dets = [Detection("person", 0.68, (0, 23, 30, 97))]

        def detect(self, _frame: np.ndarray) -> list[Detection]:
            return list(self.dets)

    det = _DynamicDet()
    md = MotionDetector(sensitivity=20.0, min_area_ratio=0.01)
    md.update(blank_frame)
    current_view = "Terrace left"

    pipeline = SurveillancePipeline(
        camera_id="cam1",
        camera_name="Terrace Camera",
        detector=det,
        motion_detector=md,
        timezone=ZoneInfo("UTC"),
        check_interval_seconds=0.1,
        heartbeat_seconds=1.0,
        confirm_frames=2,
        confirm_window_seconds=5.0,
        cooldown_seconds=10.0,
        static_confidence=0.78,
        stationary_suppress_seconds=25.0,
        get_view_key=lambda: current_view,
        on_alert=on_alert,
    )

    # Completely motionless 0.68 pillar never confirms when static_confidence=0.78
    assert await pipeline.process_frame(blank_frame, now_monotonic=1.0) is None
    assert await pipeline.process_frame(blank_frame, now_monotonic=2.5) is None
    assert alerts == []

    # Real moving human at 0.50 conf with overlapping motion still alerts cleanly
    det.dets = [Detection("person", 0.50, (240, 80, 360, 280))]
    assert await pipeline.process_frame(person_frame, now_monotonic=5.0) is None
    assert await pipeline.process_frame(blank_frame, now_monotonic=6.5) is not None
    assert len(alerts) == 1

    # Patrol sweeps away to other checkpoints for 120s (> 25s), then returns to Terrace left
    det.dets = []
    current_view = "Rear door"
    assert await pipeline.process_frame(blank_frame, now_monotonic=70.0) is None
    current_view = "Terrace right"
    assert await pipeline.process_frame(blank_frame, now_monotonic=130.0) is None

    # Returning to Terrace left with the still object still present keeps anchor suppressed
    current_view = "Terrace left"
    md.update(blank_frame)
    det.dets = [Detection("person", 0.80, (244, 80, 364, 280))]
    assert await pipeline.process_frame(blank_frame, now_monotonic=140.0) is None
    assert await pipeline.process_frame(blank_frame, now_monotonic=142.0) is None
    assert len(alerts) == 1

    # Once spot clears for >25s while actively watching Terrace left, anchor expires cleanly
    det.dets = []
    assert await pipeline.process_frame(blank_frame, now_monotonic=170.0) is None
    assert pipeline._static_anchors == []
