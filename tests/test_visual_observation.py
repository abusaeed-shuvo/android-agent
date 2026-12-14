"""Phase 5: visual observation, safe grounding, secret filtering, CLI."""

import json

import pytest

from agent.cli import format_visual_summary
from agent.llm_planner import (
    LlmPlanner,
    LlmPlannerError,
    _observed_centres,
    _visual_candidate_centres,
    compact_observation,
)
from agent.models import AgentSession
from agent.planner import AmbiguousTaskError, DeterministicMockPlanner
from device.adb import DeviceInfo
from vision.models import (
    Bounds,
    DeviceSummary,
    OcrElement,
    ScreenObservation,
    UiElement,
    VisualElement,
    VisualObservation,
    is_sensitive_text,
)
from vision.visual import build_visual_observation

W, H = 1080, 2400


def b(l=100, t=200, r=300, bo=260):
    return Bounds(left=l, top=t, right=r, bottom=bo)


def hierarchy_el(label="Settings", bounds=None, **kw):
    kw.setdefault("clickable", True)
    kw.setdefault("enabled", True)
    return UiElement(text=label, bounds=bounds or b(), source="hierarchy", **kw)


def ocr_el(text="Play", conf=0.9, bounds=None):
    return OcrElement(
        text=text, confidence=conf, bounds=bounds or b(400, 600, 600, 660)
    )


def obs_with(elements=(), ocr=(), visual=None):
    return ScreenObservation.now(
        device=DeviceSummary(width=W, height=H),
        elements=list(elements),
        ocr=list(ocr),
        visual=visual,
    )


class FakeTransport:
    def __init__(self, body=""):
        self.body = body
        self.posts = []

    def post(self, url, payload, timeout):
        self.posts.append((url, payload, timeout))
        return 200, self.body

    def get(self, url, timeout):
        return 200, "{}"


def envelope(content):
    return json.dumps({"choices": [{"message": {"content": content}}]})


def llm(body):
    return LlmPlanner(transport=FakeTransport(body=envelope(body)))


def model_body(actions, status="action_available"):
    return json.dumps(
        {"status": status, "reasoning": "r", "actions": actions, "is_complete": True}
    )


# --- secret filtering -------------------------------------------------------


@pytest.mark.parametrize(
    "txt",
    [
        "Password",
        "Enter PIN",
        "OTP 482913",
        "your secret token",
        "api_key=abc",
        "verification code",
        "4821",
        "123456",
        "aB3dE5fG7hJ9kL2mN4pQ",  # token-like >=20 with digits
    ],
)
def test_sensitive_text_detected(txt):
    assert is_sensitive_text(txt)


@pytest.mark.parametrize("txt", ["Settings", "Play", "Battery 87%", "Hello world"])
def test_non_sensitive_text_passes(txt):
    assert not is_sensitive_text(txt)


def test_secret_ocr_excluded_from_visual_texts_and_candidates():
    v = build_visual_observation(
        [
            ocr_el("PIN 4821", bounds=b(400, 600, 600, 660)),
            ocr_el("Play", bounds=b(100, 900, 300, 960)),
        ],
        width=W,
        height=H,
    )
    assert [t.text for t in v.texts] == ["Play"]
    assert all("4821" not in c.label for c in v.candidates)


def test_secret_ocr_excluded_from_compact_prompt():
    o = obs_with(
        elements=[hierarchy_el()],
        ocr=[ocr_el("Password: hunter2x"), ocr_el("Play"), ocr_el("123456")],
    )
    prompt = compact_observation(o, task="open settings")
    assert "hunter2x" not in prompt
    assert "123456" not in prompt
    assert "Play" in prompt


def test_secret_never_in_session_log():
    s = AgentSession(task="type Tr0ub4dorSecret99")
    assert "Tr0ub4dorSecret99" not in str(s.log_record())
    assert "redacted" in s.log_record()["task"]


# --- visual model invariants ---------------------------------------------


def test_visual_element_verified_only_for_uiautomator():
    with pytest.raises(ValueError):
        VisualElement(
            label="Play", bounds=b(), source="tesseract", verified_clickable=True
        )
    with pytest.raises(ValueError):
        VisualElement(
            label="Play",
            bounds=b(),
            source="future_vision_model",
            verified_clickable=True,
        )
    ok = VisualElement(
        label="Settings", bounds=b(), source="uiautomator", verified_clickable=True
    )
    assert ok.verified_clickable


def test_build_visual_verified_only_from_clickable_hierarchy():
    v = build_visual_observation(
        [ocr_el("Play")],
        [
            hierarchy_el(),
            hierarchy_el("Label", bounds=b(0, 900, 200, 960), clickable=False),
        ],
        width=W,
        height=H,
    )
    assert [c.label for c in v.verified_candidates] == ["Settings"]
    assert v.verified_candidates[0].source == "uiautomator"
    assert [c.label for c in v.unverified_candidates] == ["Play"]
    assert all(not c.verified_clickable for c in v.unverified_candidates)


def test_build_visual_bounds_validated_against_screenshot():
    outside = ocr_el("Far", bounds=b(2000, 2000, 3000, 3000))
    v = build_visual_observation([outside, ocr_el("Near")], width=W, height=H)
    assert [t.text for t in v.texts] == ["Near"]


def test_build_visual_dedupes_overlapping_ocr():
    a = ocr_el("Play", conf=0.9)
    dup = ocr_el("Play", conf=0.5, bounds=b(405, 605, 595, 655))
    v = build_visual_observation([dup, a], width=W, height=H)
    assert len(v.texts) == 1 and v.texts[0].confidence == 0.9


def test_build_visual_confidence_and_cap():
    items = [
        ocr_el(f"Item{i}", conf=0.9, bounds=b(0, i * 100, 100, i * 100 + 50))
        for i in range(10)
    ]
    v = build_visual_observation(
        items, width=W, height=H, max_results=3, min_confidence=0.95
    )
    assert v.texts == [] and v.status == "empty"
    v2 = build_visual_observation(items, width=W, height=H, max_results=3)
    assert len(v2.texts) == 3


def test_build_visual_not_requested_and_empty_statuses():
    assert build_visual_observation([], requested=False).status == "not_requested"
    assert build_visual_observation([], width=W, height=H).status == "empty"
    assert build_visual_observation([ocr_el()], width=W, height=H).status == "available"


def test_observe_visual_unavailable_when_tesseract_missing(tmp_path, monkeypatch):
    from PIL import Image

    import vision.ocr as ocr_module
    from vision.visual import observe_visual

    img = tmp_path / "shot.png"
    Image.new("RGB", (100, 100)).save(img)
    monkeypatch.setattr(ocr_module.shutil, "which", lambda _: None)
    v = observe_visual(img, width=W, height=H)
    assert v.status == "unavailable" and v.texts == [] and v.candidates == []


# --- grounding gate ----------------------------------------------------------


def test_observed_centres_hierarchy_only():
    o = obs_with(
        elements=[
            hierarchy_el(),
            UiElement(text="Play", bounds=b(400, 600, 600, 660), source="ocr"),
        ],
        ocr=[ocr_el()],
    )
    centres = _observed_centres(o)
    assert (200, 230) in centres
    assert (500, 630) not in centres
    assert (500, 630) not in centres


def test_visual_candidate_centres_are_separate():
    o = obs_with(elements=[hierarchy_el()], ocr=[ocr_el()])
    assert (500, 630) in _visual_candidate_centres(o)
    assert (500, 630) not in _observed_centres(o)


def test_llm_ocr_only_tap_rejected_by_gate():
    body = model_body([{"type": "tap", "x": 500, "y": 630, "label": "Play"}])
    with pytest.raises(LlmPlannerError, match="unverified OCR"):
        llm(body).plan("tap play", obs_with(ocr=[ocr_el()], elements=[]))


def test_llm_hierarchy_tap_still_grounded():
    body = model_body([{"type": "tap", "x": 200, "y": 230, "label": "Settings"}])
    plan = llm(body).plan("open settings", obs_with(elements=[hierarchy_el()]))
    assert plan.actions[0].x == 200 and plan.actions[0].y == 230


def test_mock_planner_ignores_ocr_only_target():
    o = obs_with(
        elements=[UiElement(text="Play", bounds=b(400, 600, 600, 660), source="ocr")]
    )
    with pytest.raises(AmbiguousTaskError):
        DeterministicMockPlanner().plan("tap Play", o)


def test_mock_planner_hierarchy_tap_unchanged():
    plan = DeterministicMockPlanner().plan(
        "tap Settings", obs_with(elements=[hierarchy_el()])
    )
    assert plan.actions[0].x == 200


def test_empty_unity_hierarchy_no_ocr_llm_cannot_invent_tap():
    body = model_body([{"type": "tap", "x": 540, "y": 1200}])
    with pytest.raises(LlmPlannerError):
        llm(body).plan("jump", obs_with())
    body2 = model_body([], status="more_information_required")
    assert llm(body2).plan("jump", obs_with()).status == "more_information_required"


def test_compact_shows_ocr_bounds_as_unverified():
    visual = build_visual_observation([ocr_el()], [hierarchy_el()], width=W, height=H)
    o = obs_with(elements=[hierarchy_el()], ocr=[ocr_el()], visual=visual)
    prompt = compact_observation(o, task="play")
    assert "Unverified visual candidates" in prompt
    assert "verified_clickable=false" in prompt
    assert "bounds=[400,600,600,660]" in prompt
    assert "visual_status=available" in prompt


def test_compact_empty_hierarchy_with_ocr_text():
    visual = build_visual_observation([ocr_el()], [], width=W, height=H)
    o = obs_with(ocr=[ocr_el()], visual=visual)
    prompt = compact_observation(o, task="play")
    assert "Play" in prompt and "no actionable elements" in prompt


# --- CLI summary ---------------------------------------------------------------


def test_cli_visual_summary_separates_and_redacts():
    visual = build_visual_observation(
        [ocr_el("Play"), ocr_el("PIN 9999")], [hierarchy_el()], width=W, height=H
    )
    o = obs_with(elements=[hierarchy_el()], visual=visual)
    lines = format_visual_summary(o)
    out = "\n".join(lines)
    assert "Verified hierarchy targets: 1" in out
    assert "Unverified visual candidates" in out
    assert "Play" in out and "9999" not in out


def test_cli_visual_summary_unavailable_and_not_requested():
    lines = format_visual_summary(obs_with())
    assert "not requested" in "\n".join(lines)
    v = VisualObservation(status="unavailable", limitations=["x"])
    out = "\n".join(format_visual_summary(obs_with(visual=v)))
    assert "unavailable" in out


def test_screen_observation_visual_json_roundtrip():
    v = build_visual_observation([ocr_el()], [hierarchy_el()], width=W, height=H)
    o = obs_with(elements=[hierarchy_el()], visual=v)
    data = json.loads(o.to_json())
    assert data["visual"]["status"] == "available"
    assert data["visual"]["candidates"][0]["verified_clickable"] is True
    assert data["visual"]["texts"][0]["source"] == "tesseract"


def test_observe_screen_visual_path_degrades_without_tesseract(
    tmp_path, fake_run, monkeypatch
):
    """observe_screen(visual=True) with no tesseract: status unavailable, no crash, hierarchy intact."""
    from unittest.mock import MagicMock

    import vision.screen_observer as observer_module

    fake_run.return_value = MagicMock(
        returncode=0, stdout=b"\x89PNG\r\n\x1a\n" + b"x" * 20, stderr=""
    )
    monkeypatch.setattr(
        observer_module,
        "get_device_info",
        lambda *a, **k: (
            (_ for _ in ()).throw(Exception())
            if False
            else DeviceInfo(model="SM", width=W, height=H)
        ),
    )
    # client info path: stub via AdbClient method instead
    from device.adb import AdbClient

    monkeypatch.setattr(
        AdbClient,
        "get_device_info",
        lambda self: DeviceInfo(model="SM", width=W, height=H),
    )
    import vision.ocr as ocr_module

    monkeypatch.setattr(ocr_module.shutil, "which", lambda _: None)
    client = AdbClient(adb_path="adb")
    out = observer_module.observe_screen(
        tmp_path / "s.png", client=client, hierarchy=False, visual=True
    )
    assert out.visual is not None and out.visual.status == "unavailable"
    assert out.elements == []  # hierarchy workflow unaffected


# --- OCR hardening via existing parser -------------------------------------


def test_malformed_tsv_rows_skipped(tmp_path, monkeypatch):
    from PIL import Image

    import vision.ocr as ocr_module
    from vision.ocr import run_ocr

    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    bad_rows = [
        "5\t1\t1\t1\t1\t1\t10\t20\t90\t30\tnotanumber\tBad",
        "5\t1\t1\t1\t1\t2\t10\t60\t-5\t30\t90.0\tNegSize",
        "5\t1\t1\t1\t1\t3\t10\t100\t90\t30\t150.0\tOverConf",
        "5\t1\t1\t1\t1\t4\tx\ty\tz\tw\t90.0\tBadCoords",
        "5\t1\t1\t1\t1\t5\t10\t140\t90\t30\t92.0\tGood",
    ]
    img = tmp_path / "s.png"
    Image.new("RGB", (300, 300)).save(img)
    import unittest.mock as um

    monkeypatch.setattr(
        ocr_module.subprocess,
        "run",
        um.MagicMock(
            return_value=um.MagicMock(
                returncode=0, stdout="\n".join([header, *bad_rows]), stderr=""
            )
        ),
    )
    results = run_ocr(img, tesseract_path="tesseract")
    assert [r.text for r in results] == ["Good"]


def test_observe_visual_timeout_degrades(tmp_path, monkeypatch):
    import subprocess
    import unittest.mock as um

    from PIL import Image

    import vision.ocr as ocr_module
    from vision.visual import observe_visual

    img = tmp_path / "s.png"
    Image.new("RGB", (100, 100)).save(img)
    monkeypatch.setattr(
        ocr_module.subprocess,
        "run",
        um.MagicMock(side_effect=subprocess.TimeoutExpired(cmd="tesseract", timeout=1)),
    )
    v = observe_visual(img, timeout=1)
    assert v.status == "unavailable"
