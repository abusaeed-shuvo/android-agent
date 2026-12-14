#!/usr/bin/env python3
"""Structured screen-understanding models and coordinate helpers.

Observation only: nothing here taps, types, or otherwise acts on the device.
Models are Pydantic so a :class:`ScreenObservation` serializes cleanly to JSON.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Source = Literal["hierarchy", "ocr"]

# Provenance of a visually identified target. Only ``uiautomator`` targets
# backed by a clickable hierarchy element are ever verified; ``tesseract``
# and ``future_vision_model`` are unverified by construction (Phase 5).
VisualSource = Literal["uiautomator", "tesseract", "future_vision_model"]

VisualStatus = Literal["not_requested", "available", "empty", "unavailable"]

# Phase 6: what kind of thing a vision-model candidate appears to be.
VisualCandidateType = Literal["text", "icon", "button", "other"]


class Bounds(BaseModel):
    """Axis-aligned screen bounds in device pixels."""

    left: int
    top: int
    right: int
    bottom: int

    @model_validator(mode="after")
    def _check_order(self) -> Bounds:
        if self.right < self.left or self.bottom < self.top:
            raise ValueError(
                f"Invalid bounds: right/bottom must be >= left/top, got {self}"
            )
        return self

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center_x(self) -> int:
        return (self.left + self.right) // 2

    @property
    def center_y(self) -> int:
        return (self.top + self.bottom) // 2


def bounds_center(bounds: Bounds) -> tuple[int, int]:
    """Return the integer center point of ``bounds`` (tap-ready coordinates)."""
    return bounds.center_x, bounds.center_y


def validate_coordinates(x: int, y: int, width: int, height: int) -> tuple[int, int]:
    """Validate integer coordinates against display dimensions.

    Mirrors the controller's semantics: ``0 <= x < width`` and
    ``0 <= y < height``. Raises ``ValueError``/``TypeError`` on bad input.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid display dimensions: {width}x{height}")
    for name, value in (("X", x), ("Y", y)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Invalid {name} coordinate: {value!r} (expected int)")
    if not (0 <= x < width):
        raise ValueError(f"Invalid X coordinate: {x} (display width {width})")
    if not (0 <= y < height):
        raise ValueError(f"Invalid Y coordinate: {y} (display height {height})")
    return x, y


def is_within_display(
    bounds: Bounds, width: int | None, height: int | None
) -> bool | None:
    """True if bounds fit inside the display; None if size unknown."""
    if width is None or height is None:
        return None
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid display dimensions: {width}x{height}")
    return (
        bounds.left >= 0
        and bounds.top >= 0
        and bounds.right <= width
        and bounds.bottom <= height
    )


class UiElement(BaseModel):
    """One element from the Android UI hierarchy."""

    text: str = ""
    content_description: str = ""
    resource_id: str = ""
    class_name: str = ""
    package_name: str = ""
    clickable: bool = False
    scrollable: bool = False
    focused: bool = False
    enabled: bool = False
    bounds: Bounds | None = None
    source: Source = "hierarchy"
    within_display: bool | None = None

    @property
    def label(self) -> str:
        """Best available human label: text, else content description."""
        return self.text or self.content_description


class OcrElement(BaseModel):
    """One OCR-recognized word/region with confidence and location."""

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bounds: Bounds | None = None
    source: Source = "ocr"

    @property
    def center_x(self) -> int | None:
        return self.bounds.center_x if self.bounds is not None else None

    @property
    def center_y(self) -> int | None:
        return self.bounds.center_y if self.bounds is not None else None


# --- Phase 5: visual observation -------------------------------------------
# OCR text is *detected text*, not an Android interactive element. Visual
# candidates derived from it are never verified clickable targets.

_SECRET_WORD_RE = re.compile(
    r"(?i)\b(password|passwd|passcode|pin|otp|secret|token|auth(?:entication|code)?"
    r"|verification\s+code|one[- ]?time\s+code|api[-_ ]?key|access[-_ ]?key)\b"
)
# Long unbroken alphanumeric runs (token-like) and standalone digit runs of
# PIN/OTP length. Applied per-token so ordinary words/labels pass.
_TOKEN_LIKE_RE = re.compile(r"^[A-Za-z0-9+/=_-]{20,}$")
_DIGIT_RUN_RE = re.compile(r"^\d{4,8}$")


def is_sensitive_text(text: str) -> bool:
    """True if ``text`` looks like a password/PIN/OTP/token (never prompt/log).

    Conservative by design: secret keywords, token-like runs (>=20 chars,
    mixed classes or long), and standalone 4-8 digit runs are sensitive.
    Context matters only through keywords (e.g. "PIN 4821" is sensitive;
    a bare year-like "2026" alone is a 4-digit run and is treated sensitive
    -- the safe direction for prompts/logs).
    """
    raw = (text or "").strip()
    if not raw:
        return False
    if _SECRET_WORD_RE.search(raw):
        return True
    for tok in re.findall(r"[A-Za-z0-9+/=_-]+", raw):
        if _DIGIT_RUN_RE.fullmatch(tok):
            return True
        if _TOKEN_LIKE_RE.fullmatch(tok) and (
            any(c.isdigit() for c in tok) or len(tok) >= 32
        ):
            return True
    return False


class VisualText(BaseModel):
    """Text recognized in the screenshot (OCR). Not an interactive element."""

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bounds: Bounds | None = None
    source: VisualSource = "tesseract"
    within_display: bool | None = None

    @property
    def center_x(self) -> int | None:
        return self.bounds.center_x if self.bounds is not None else None

    @property
    def center_y(self) -> int | None:
        return self.bounds.center_y if self.bounds is not None else None


class VisualElement(BaseModel):
    """A visually identified *possible* target with provenance.

    ``verified_clickable`` is True only for ``uiautomator`` targets backed
    by a clickable hierarchy element. OCR/vision-model candidates are
    always unverified in this phase; their centre must never be silently
    converted into an executable tap.
    """

    label: str = ""
    bounds: Bounds | None = None
    source: VisualSource
    # Phase 6 (vision-model candidates only; default keeps OCR/hierarchy
    # construction unchanged): text / icon / button-like / other.
    candidate_type: VisualCandidateType = "other"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    verified_clickable: bool = False
    within_display: bool | None = None

    @model_validator(mode="after")
    def _check_verified(self) -> VisualElement:
        if self.verified_clickable and self.source != "uiautomator":
            raise ValueError(
                "only uiautomator-backed targets may be verified_clickable; "
                f"{self.source!r} targets are unverified"
            )
        return self

    @property
    def center_x(self) -> int | None:
        return self.bounds.center_x if self.bounds is not None else None

    @property
    def center_y(self) -> int | None:
        return self.bounds.center_y if self.bounds is not None else None


class VisualObservation(BaseModel):
    """Visual (screenshot-derived) observation alongside the hierarchy.

    ``status`` distinguishes not-requested / available / empty (ran, found
    nothing) / unavailable (e.g. Tesseract missing). ``limitations`` is
    human-readable and never contains recognized screen text.
    """

    status: VisualStatus = "not_requested"
    width: int | None = None
    height: int | None = None
    texts: list[VisualText] = Field(default_factory=list)
    candidates: list[VisualElement] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    # Phase 6: optional multimodal-provider result summary. Candidates from
    # the vision model live in ``candidates`` with source=
    # "future_vision_model" (always unverified). ``screen_description`` /
    # ``visible_text`` are secret-filtered and size-capped by trusted code.
    vision_status: VisualStatus | None = None
    screen_description: str = ""
    visible_text: list[str] = Field(default_factory=list)
    target_visible: bool | None = None
    ambiguous: bool = False
    uncertainties: list[str] = Field(default_factory=list)
    screenshot_sha256: str = (
        ""  # trusted-code hash of analyzed screenshot (approval binding)
    )

    @property
    def verified_candidates(self) -> list[VisualElement]:
        return [c for c in self.candidates if c.verified_clickable]

    @property
    def unverified_candidates(self) -> list[VisualElement]:
        return [c for c in self.candidates if not c.verified_clickable]


class ScreenshotInfo(BaseModel):
    path: str
    width: int | None = None
    height: int | None = None


class DeviceSummary(BaseModel):
    model: str | None = None
    android_version: str | None = None
    width: int | None = None
    height: int | None = None


def _normalize_text(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def is_duplicate(
    ocr: OcrElement, elements: list[UiElement], *, max_distance_px: float = 48.0
) -> bool:
    """True if a hierarchy element matches OCR text near the same location."""
    if ocr.bounds is None or ocr.center_x is None or ocr.center_y is None:
        return False
    needle = _normalize_text(ocr.text)
    if not needle:
        return False
    for el in elements:
        if el.bounds is None:
            continue
        haystacks = {_normalize_text(el.text), _normalize_text(el.content_description)}
        if needle not in haystacks:
            continue
        dx = ocr.center_x - el.bounds.center_x
        dy = ocr.center_y - el.bounds.center_y
        if math.hypot(dx, dy) <= max_distance_px:
            return True
    return False


def merge_elements(
    hierarchy: list[UiElement],
    ocr: list[OcrElement],
    *,
    max_distance_px: float = 48.0,
) -> list[UiElement]:
    """Combine hierarchy + OCR elements, dropping OCR duplicates.

    Hierarchy elements keep ``source="hierarchy"``; non-duplicate OCR results
    are appended with ``source="ocr"`` so provenance is never lost. OCR rows
    that duplicate a hierarchy element stay available in the observation's
    separate ``ocr`` list.
    """
    merged = list(hierarchy)
    for item in ocr:
        if is_duplicate(item, hierarchy, max_distance_px=max_distance_px):
            continue
        merged.append(UiElement(text=item.text, bounds=item.bounds, source="ocr"))
    return merged


def tap_coordinates(element: UiElement) -> tuple[int, int]:
    """Return (x, y) center coordinates for an element. Does NOT tap."""
    if element.bounds is None:
        raise ValueError("Element has no bounds; cannot derive tap coordinates")
    return bounds_center(element.bounds)


class ScreenObservation(BaseModel):
    """Unified, JSON-serializable representation of one observed screen."""

    timestamp: str
    device: DeviceSummary | None = None
    screenshot: ScreenshotInfo | None = None
    elements: list[UiElement] = Field(default_factory=list)
    ocr: list[OcrElement] = Field(default_factory=list)
    # Phase 5: optional screenshot-derived visual observation. None when
    # visual extraction was not requested (backward compatible).
    visual: VisualObservation | None = None

    @classmethod
    def now(cls, **kwargs: object) -> ScreenObservation:
        """Build an observation stamped with the current local time (ISO 8601)."""
        return cls(timestamp=datetime.now().astimezone().isoformat(), **kwargs)  # type: ignore[arg-type]

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    serial: str | None = None
