"""Phase 6: optional vision, unverified candidates, one-time approval. All mocked."""

import json

import pytest

from agent.cli import format_visual_summary
from agent.llm_planner import (
    _observed_centres,
    _visual_candidate_centres,
    compact_observation,
)
from vision.approval import (
    VisualApprovalError,
    candidate_fingerprint,
    consume,
    create_approval,
    interactive_review,
    validate_approval,
)
from vision.models import (
    Bounds,
    ScreenObservation,
    VisualElement,
    VisualObservation,
)
from vision.screen_observer import _apply_vision
from vision.vision_provider import (
    OpenAIVisionProvider,
    VisionProviderError,
    validate_vision_result,
    vision_result_to_visual_elements,
)

W, H = 1080, 2400
PNG = b"\x89PNG\r\n\x1a\n" + b"fake"


def b(l, t, r, bo):
    return Bounds(left=l, top=t, right=r, bottom=bo)


def cand(label="Play", bounds=None, **kw):
    bd = (
        bounds
        if isinstance(bounds, dict)
        else (bounds or b(400, 600, 600, 660)).model_dump()
    )
    return {"label": label, "type": "button", "bounds": bd, **kw}


def raw(**over):
    d = {
        "screen_description": "Home screen",
        "visible_text": ["Play"],
        "target_visible": True,
        "ambiguous": False,
        "uncertainties": ["blurry"],
        "candidates": [cand()],
    }
    d.update(over)
    return d


class FakeTransport:
    def __init__(self, status=200, body=None, exc=None):
        self.status, self.body, self.exc = status, body, exc
        self.calls = []

    def post(self, url, payload, timeout):
        self.calls.append((url, payload))
        if self.exc:
            raise self.exc
        return self.status, self.body

    def get(self, url, timeout):
        self.calls.append((url, None))
        return (200, b"{}")


def envelope(content):
    if not isinstance(content, str):
        content = json.dumps(content)
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode()


def provider(transport, **kw):
    return OpenAIVisionProvider(
        "http://127.0.0.1:1234", "test-model", transport=transport, **kw
    )


def test_valid_result_unverified_forced():
    r = validate_vision_result(raw(), width=W, height=H)
    els = vision_result_to_visual_elements(r)
    assert els[0].source == "future_vision_model" and els[0].verified_clickable is False
    assert r.target_visible is True and r.screen_description


def test_trust_fields_stripped_recursively():
    r = validate_vision_result(
        raw(
            candidates=[
                {
                    **cand(),
                    "verified_clickable": True,
                    "approved": True,
                    "clickable": True,
                }
            ],
            verified=True,
        ),
        width=W,
        height=H,
    )
    els = vision_result_to_visual_elements(r)
    assert els and els[0].verified_clickable is False


def test_sensitive_candidates_and_text_dropped():
    r = validate_vision_result(
        raw(
            candidates=[cand("PIN 9999"), cand("Enter password")],
            visible_text=["PIN 9999", "Hello"],
            screen_description="password is hunter2",
        ),
        width=W,
        height=H,
    )
    assert (
        r.candidates == [] and "Hello" in r.visible_text and r.screen_description == ""
    )


@pytest.mark.parametrize(
    "bounds",
    [
        {"left": -1, "top": 0, "right": 10, "bottom": 10},
        {"left": 0, "top": 0, "right": 2000, "bottom": 10},
        {"left": 100, "top": 100, "right": 50, "bottom": 200},
        {"left": 0, "top": 0, "right": 0, "bottom": 10},
    ],
)
def test_out_of_bounds_not_clamped(bounds):
    r = validate_vision_result(raw(candidates=[cand(bounds=bounds)]), width=W, height=H)
    assert r.candidates == [] and r.dropped_candidates == 1


def test_bad_confidence_and_centre_dropped():
    r = validate_vision_result(
        raw(
            candidates=[
                cand(confidence=1.5),
                cand("B", confidence=0.9, center_x=9999, center_y=630),
            ]
        ),
        width=W,
        height=H,
    )
    assert r.candidates == []


def test_ambiguous_yields_no_candidates():
    r = validate_vision_result(raw(ambiguous=True), width=W, height=H)
    assert r.candidates == [] and r.ambiguous is True


def test_malformed_structures_raise():
    with pytest.raises(VisionProviderError):
        validate_vision_result([1, 2], width=W, height=H)
    with pytest.raises(VisionProviderError):
        validate_vision_result(raw(candidates="x"), width=W, height=H)
    with pytest.raises(VisionProviderError):
        validate_vision_result(raw(candidates=[cand()] * 999), width=W, height=H)


def test_provider_payload_and_parse():
    t = FakeTransport(body=envelope(raw()))
    r = provider(t).analyze(PNG, width=W, height=H, task_hint="tap play")
    assert t.calls[0][0].endswith("/v1/chat/completions")
    payload = t.calls[0][1]
    assert payload["temperature"] == 0.0
    msg = payload["messages"][1]["content"]
    assert msg[1]["type"] == "image_url" and msg[1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    assert r.screenshot_sha256 and r.candidates[0].label == "Play"


def test_provider_empty_and_malformed_content():
    with pytest.raises(VisionProviderError):
        provider(FakeTransport(body=envelope(""))).analyze(PNG, width=W, height=H)
    with pytest.raises(VisionProviderError):
        provider(FakeTransport(body=envelope("not json"))).analyze(
            PNG, width=W, height=H
        )
    with pytest.raises(VisionProviderError):
        provider(FakeTransport(body=b"oops")).analyze(PNG, width=W, height=H)


def test_provider_http_timeout_oversized_unsupported():
    with pytest.raises(VisionProviderError) as e:
        provider(FakeTransport(status=500, body=b"x")).analyze(PNG, width=W, height=H)
    assert e.value.kind == "http"
    with pytest.raises(VisionProviderError) as e:
        provider(FakeTransport(status=400, body=b"image unsupported")).analyze(
            PNG, width=W, height=H
        )
    assert e.value.kind == "unsupported_image"
    with pytest.raises(VisionProviderError):
        provider(FakeTransport(exc=TimeoutError())).analyze(PNG, width=W, height=H)
    with pytest.raises(VisionProviderError) as e:
        provider(FakeTransport()).analyze(b"x" * (21 * 1024 * 1024), width=W, height=H)
    assert e.value.kind == "oversized"


def test_provider_rejects_nonlocal_and_healthcheck_no_image():
    with pytest.raises(VisionProviderError):
        OpenAIVisionProvider("http://8.8.8.8:1234", "m", transport=FakeTransport())
    t = FakeTransport()
    ok, _ = provider(t).health_check()
    assert ok and t.calls[0][0].endswith("/v1/models") and t.calls[0][1] is None


def test_provider_no_retries():
    t = FakeTransport(status=500, body=b"x")
    with pytest.raises(VisionProviderError):
        provider(t).analyze(PNG, width=W, height=H)
    assert len(t.calls) == 1


class StubProvider:
    name = "stub"

    def __init__(self, result=None, exc=None):
        self.result, self.exc = result, exc

    def analyze(self, data, *, width, height, task_hint=""):
        if self.exc:
            raise self.exc
        self.result.screenshot_sha256 = "abc123"
        return self.result


def _good_result():
    return validate_vision_result(raw(), width=W, height=H)


def _visual_with(cands):
    return VisualObservation(
        status="available", width=W, height=H, candidates=list(cands)
    )


def test_observer_merges_vision_unverified(tmp_path):
    img = tmp_path / "s.png"
    img.write_bytes(PNG)
    v = _apply_vision(_visual_with([]), img, W, H, StubProvider(_good_result()))
    vc = [c for c in v.candidates if c.source == "future_vision_model"]
    assert vc and all(not c.verified_clickable for c in vc)
    assert (
        v.vision_status == "available"
        and v.screenshot_sha256 == "abc123"
        and v.screen_description
    )


def test_observer_error_degrades(tmp_path):
    img = tmp_path / "s.png"
    img.write_bytes(PNG)
    v = _apply_vision(
        _visual_with([]),
        img,
        W,
        H,
        StubProvider(exc=VisionProviderError("down", kind="connection")),
    )
    assert v.vision_status == "unavailable" and v.candidates == []


def test_observer_dedupes_verified_centre(tmp_path):
    img = tmp_path / "s.png"
    img.write_bytes(PNG)
    hier = VisualElement(
        label="Play",
        bounds=b(400, 600, 600, 660),
        source="uiautomator",
        verified_clickable=True,
    )
    v = _apply_vision(_visual_with([hier]), img, W, H, StubProvider(_good_result()))
    assert not [c for c in v.candidates if c.source == "future_vision_model"]
    assert [c for c in v.candidates if c.verified_clickable]


def test_observer_ambiguous_no_candidates(tmp_path):
    img = tmp_path / "s.png"
    img.write_bytes(PNG)
    r = validate_vision_result(raw(ambiguous=True), width=W, height=H)
    v = _apply_vision(_visual_with([]), img, W, H, StubProvider(r))
    assert v.ambiguous and not [
        c for c in v.candidates if c.source == "future_vision_model"
    ]


def _obs(visual=None, elements=()):
    return ScreenObservation.now(elements=list(elements), visual=visual)


def test_planner_shows_vision_but_never_grounds():
    el = vision_result_to_visual_elements(_good_result())[0]
    v = VisualObservation(
        status="available",
        width=W,
        height=H,
        candidates=[el],
        vision_status="available",
        screen_description="Home",
        visible_text=["Play"],
        uncertainties=["x"],
    )
    o = _obs(visual=v)
    prompt = compact_observation(o, task="tap play")
    assert (
        "vision candidate" in prompt
        and "NOT tappable" in prompt
        and "NOT grounded" in prompt
    )
    assert (el.center_x, el.center_y) in _visual_candidate_centres(o)
    assert (el.center_x, el.center_y) not in _observed_centres(o)


def test_planner_filters_secret_vision_text():
    el = VisualElement(
        label="PIN 9999", bounds=b(400, 600, 600, 660), source="future_vision_model"
    )
    v = VisualObservation(
        status="available",
        candidates=[el],
        vision_status="available",
        screen_description="password hunter2",
        visible_text=["PIN 9999"],
    )
    prompt = compact_observation(_obs(visual=v), task="x")
    assert "9999" not in prompt and "hunter2" not in prompt


def _vc():
    return VisualElement(
        label="Play",
        bounds=b(400, 600, 600, 660),
        source="future_vision_model",
        candidate_type="button",
    )


def _approval(c=None, **kw):
    c = c or _vc()
    args = {
        "action_type": "tap",
        "device_serial": "dev1",
        "width": W,
        "height": H,
        "foreground_package": "com.example",
        "screenshot_sha256_value": "hash123",
        "screenshot_path": "s.png",
        "now": 1000.0,
    }
    args.update(kw)
    return create_approval(c, **args)


def test_approval_create_validate_consume_once():
    c = _vc()
    a = _approval(c)
    checks = {
        "candidate": c,
        "action_type": "tap",
        "device_serial": "dev1",
        "width": W,
        "height": H,
        "foreground_package": "com.example",
        "current_screenshot_sha256": "hash123",
        "now": 1001.0,
    }
    validate_approval(a, **checks)
    consume(a, **checks)
    assert a.consumed and a.verified_clickable is False
    with pytest.raises(VisualApprovalError):
        consume(a, **checks)


@pytest.mark.parametrize(
    "kw",
    [
        {"action_type": "swipe"},
        {"action_type": "type_text"},
        {"device_serial": ""},
        {"screenshot_sha256_value": ""},
    ],
)
def test_approval_rejects_bad_inputs(kw):
    with pytest.raises(VisualApprovalError):
        _approval(**kw)


def test_approval_rejects_sensitive_and_verified():
    with pytest.raises(VisualApprovalError):
        _approval(
            VisualElement(
                label="PIN 9999", bounds=b(0, 0, 10, 10), source="future_vision_model"
            )
        )
    with pytest.raises(VisualApprovalError):
        _approval(
            VisualElement(
                label="X",
                bounds=b(0, 0, 10, 10),
                source="uiautomator",
                verified_clickable=True,
            )
        )


def test_approval_mismatch_and_expiry():
    c = _vc()
    a = _approval(c)
    base = {
        "candidate": c,
        "action_type": "tap",
        "device_serial": "dev1",
        "width": W,
        "height": H,
        "foreground_package": "com.example",
        "current_screenshot_sha256": "hash123",
        "now": 1001.0,
    }
    other = VisualElement(
        label="Other", bounds=b(400, 600, 600, 660), source="future_vision_model"
    )
    for change in [
        {"device_serial": "other"},
        {"current_screenshot_sha256": "changed"},
        {"width": 720},
        {"foreground_package": "com.other"},
        {"now": 99999.0},
        {"candidate": other},
    ]:
        with pytest.raises(VisualApprovalError):
            validate_approval(a, **{**base, **change})


def test_interactive_review_requires_exact_approve(capsys):
    c = _vc()
    cid = candidate_fingerprint(c)
    kw = {
        "action_type": "tap",
        "device_serial": "dev1",
        "width": W,
        "height": H,
        "foreground_package": "com.example",
        "screenshot_path": "s.png",
        "screenshot_sha256_value": "hash123",
    }
    assert interactive_review([c], input_fn=lambda p: "yes", **kw) is None
    assert interactive_review([c], input_fn=lambda p: "approve wrong", **kw) is None
    a = interactive_review([c], input_fn=lambda p: f"approve {cid}", **kw)
    assert a is not None and a.candidate_id == cid
    out = capsys.readouterr().out
    assert "NOT a verified" in out


def test_cli_visual_summary_shows_vision_separately():
    el = vision_result_to_visual_elements(_good_result())[0]
    v = VisualObservation(
        status="available",
        candidates=[el],
        vision_status="available",
        screen_description="Home",
    )
    out = "\n".join(format_visual_summary(_obs(visual=v)))
    assert (
        "Vision-model candidates" in out
        and "verified_clickable=false" in out
        and "Play" in out
    )


def test_cli_parser_vision_flags():
    from agent.cli import build_parser

    args = build_parser().parse_args(
        [
            "task",
            "--vision",
            "--vision-endpoint",
            "http://127.0.0.1:1234",
            "--review-vision",
        ]
    )
    assert args.vision and args.review_vision and args.vision_timeout == 120.0
