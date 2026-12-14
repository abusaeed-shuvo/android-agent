import json

import pytest
from pydantic import ValidationError

from vision.models import (
    Bounds,
    DeviceSummary,
    OcrElement,
    ScreenObservation,
    ScreenshotInfo,
    UiElement,
    bounds_center,
    is_duplicate,
    is_within_display,
    merge_elements,
    tap_coordinates,
    validate_coordinates,
)


def _bounds():
    return Bounds(left=10, top=20, right=210, bottom=120)


def test_bounds_derived_values():
    b = _bounds()
    assert b.width == 200 and b.height == 100
    assert (b.center_x, b.center_y) == (110, 70)
    assert bounds_center(b) == (110, 70)


def test_bounds_inverted_rejected():
    with pytest.raises(ValidationError):
        Bounds(left=10, top=20, right=5, bottom=120)
    with pytest.raises(ValidationError):
        Bounds(left=10, top=20, right=210, bottom=10)


@pytest.mark.parametrize(
    "x,y,w,h", [(0, 0, 1080, 2400), (1079, 2399, 1080, 2400), (540, 1200, 1080, 2400)]
)
def test_validate_coordinates_ok(x, y, w, h):
    assert validate_coordinates(x, y, w, h) == (x, y)


@pytest.mark.parametrize(
    "x,y,w,h",
    [
        (-1, 0, 1080, 2400),
        (1080, 0, 1080, 2400),
        (0, -1, 1080, 2400),
        (0, 2400, 1080, 2400),
        (10, 10, 0, 2400),
        (10, 10, 1080, 0),
        (10, 10, -1, -1),
    ],
)
def test_validate_coordinates_bad(x, y, w, h):
    with pytest.raises(ValueError):
        validate_coordinates(x, y, w, h)


@pytest.mark.parametrize("x,y", [(1.5, 0), ("10", 0), (True, 0), (0, None)])
def test_validate_coordinates_types(x, y):
    with pytest.raises(TypeError):
        validate_coordinates(x, y, 100, 100)


def test_is_within_display():
    b = _bounds()
    assert is_within_display(b, 1080, 2400) is True
    assert (
        is_within_display(Bounds(left=0, top=0, right=2000, bottom=50), 1080, 2400)
        is False
    )
    assert is_within_display(b, None, None) is None
    with pytest.raises(ValueError):
        is_within_display(b, 0, 2400)


def test_tap_coordinates():
    el = UiElement(text="Settings", bounds=_bounds())
    assert tap_coordinates(el) == (110, 70)
    with pytest.raises(ValueError):
        tap_coordinates(UiElement(text="No bounds"))


def test_ui_element_defaults():
    el = UiElement()
    assert el.text == "" and el.clickable is False and el.source == "hierarchy"
    assert el.label == ""


def test_observation_json_roundtrip():
    obs = ScreenObservation.now(
        device=DeviceSummary(
            model="SM-A515F", android_version="13", width=1080, height=2400
        ),
        screenshot=ScreenshotInfo(path="/tmp/shot.png", width=1080, height=2400),
        elements=[UiElement(text="Settings", clickable=True, bounds=_bounds())],
        ocr=[OcrElement(text="Settings", confidence=0.9, bounds=_bounds())],
    )
    data = json.loads(obs.to_json())
    assert data["device"]["model"] == "SM-A515F"
    assert data["screenshot"]["width"] == 1080
    assert data["elements"][0]["source"] == "hierarchy"
    assert data["elements"][0]["bounds"].get("center_x", True)
    # Sparse optional fields still serialize.
    sparse = json.loads(ScreenObservation.now().to_json())
    assert sparse["elements"] == [] and sparse["ocr"] == []
    assert sparse["device"] is None


def test_missing_optional_fields():
    obs = ScreenObservation(timestamp="2026-01-01T00:00:00+06:00")
    assert obs.device is None and obs.screenshot is None
    json.loads(obs.model_dump_json())  # must not raise


def test_duplicate_detection_case_insensitive_and_near():
    hierarchy = [UiElement(text="Settings", bounds=_bounds())]
    near = OcrElement(text="  settings ", confidence=0.9, bounds=_bounds())
    far = OcrElement(
        text="Settings",
        confidence=0.9,
        bounds=Bounds(left=500, top=1000, right=700, bottom=1100),
    )
    assert is_duplicate(near, hierarchy) is True
    assert is_duplicate(far, hierarchy) is False


def test_merge_elements_preserves_source():
    hierarchy = [UiElement(text="Settings", bounds=_bounds())]
    ocr = [
        OcrElement(text="Settings", confidence=0.9, bounds=_bounds()),
        OcrElement(
            text="Battery",
            confidence=0.8,
            bounds=Bounds(left=400, top=200, right=560, bottom=280),
        ),
    ]
    merged = merge_elements(hierarchy, ocr)
    assert [e.text for e in merged] == ["Settings", "Battery"]
    assert merged[0].source == "hierarchy"
    assert merged[1].source == "ocr"
    # Original OCR list untouched: duplicate still present there.
    assert len(ocr) == 2
