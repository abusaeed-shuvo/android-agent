#!/usr/bin/env python3
"""Structured screen-understanding models and coordinate helpers.

Observation only: nothing here taps, types, or otherwise acts on the device.
Models are Pydantic so a :class:`ScreenObservation` serializes cleanly to JSON.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Source = Literal["hierarchy", "ocr"]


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

    @classmethod
    def now(cls, **kwargs: object) -> ScreenObservation:
        """Build an observation stamped with the current local time (ISO 8601)."""
        return cls(timestamp=datetime.now().astimezone().isoformat(), **kwargs)  # type: ignore[arg-type]

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    serial: str | None = None
