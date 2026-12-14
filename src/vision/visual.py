"""Phase 5 visual extraction: OCR results -> VisualObservation.

Lightweight, no new dependencies beyond optional Tesseract. OCR text is
detected text, never a verified clickable element: OCR-derived targets
are always unverified candidates. Only clickable uiautomator hierarchy
elements produce verified candidates. OCR failures degrade to
status="unavailable"; this module never raises for OCR problems.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from vision.models import (
    Bounds,
    OcrElement,
    UiElement,
    VisualElement,
    VisualObservation,
    VisualText,
    is_sensitive_text,
    is_within_display,
)
from vision.ocr import OcrError, run_ocr

DEFAULT_MAX_VISUAL_RESULTS = 50
DEFAULT_MIN_CONFIDENCE = 0.0
UNVERIFIED_LIMITATION = (
    "OCR-derived candidates are unverified visual candidates, not verified "
    "clickable Android elements; they must not be tapped automatically"
)


def _iou(a: Bounds, b: Bounds) -> float:
    ix = max(0, min(a.right, b.right) - max(a.left, b.left))
    iy = max(0, min(a.bottom, b.bottom) - max(a.top, b.top))
    inter = ix * iy
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def _valid_bounds(
    bounds: Bounds | None, width: int | None, height: int | None
) -> Bounds | None:
    """Bounds validated vs screenshot dims; None if known-outside."""
    if bounds is None:
        return None
    if (
        width is not None
        and height is not None
        and is_within_display(bounds, width, height) is not True
    ):
        return None
    return bounds


def dedupe_ocr(
    items: Sequence[OcrElement], *, iou_threshold: float = 0.5
) -> list[OcrElement]:
    """Drop overlapping OCR duplicates, keeping higher confidence first."""
    ordered = sorted(items, key=lambda o: -o.confidence)
    kept: list[OcrElement] = []
    for item in ordered:
        dup = False
        for other in kept:
            if item.bounds is not None and other.bounds is not None:
                if _iou(item.bounds, other.bounds) >= iou_threshold:
                    dup = True
                    break
                if (
                    " ".join(item.text.split()).lower()
                    == " ".join(other.text.split()).lower()
                    and item.center_x == other.center_x
                    and item.center_y == other.center_y
                ):
                    dup = True
                    break
        if not dup:
            kept.append(item)
    return kept


def build_visual_observation(
    ocr_elements: Sequence[OcrElement] | None,
    hierarchy_elements: Sequence[UiElement] = (),
    *,
    width: int | None = None,
    height: int | None = None,
    max_results: int = DEFAULT_MAX_VISUAL_RESULTS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    requested: bool = True,
) -> VisualObservation:
    """Pure OCR+hierarchy -> VisualObservation. Sensitive text excluded."""
    if max_results <= 0:
        raise ValueError("max_results must be positive")
    if not requested:
        return VisualObservation(
            status="not_requested",
            width=width,
            height=height,
            limitations=[UNVERIFIED_LIMITATION],
        )
    filtered = [o for o in (ocr_elements or []) if o.confidence >= min_confidence]
    texts: list[VisualText] = []
    candidates: list[VisualElement] = []
    for item in dedupe_ocr(filtered):
        if is_sensitive_text(item.text):
            continue
        bounds = _valid_bounds(item.bounds, width, height)
        if item.bounds is not None and bounds is None:
            continue  # outside screenshot: drop, never invent/clamp coords
        texts.append(
            VisualText(
                text=item.text,
                confidence=item.confidence,
                bounds=bounds,
                source="tesseract",
                within_display=is_within_display(bounds, width, height)
                if bounds
                else None,
            )
        )
        if bounds is not None:
            candidates.append(
                VisualElement(
                    label=item.text,
                    bounds=bounds,
                    source="tesseract",
                    confidence=item.confidence,
                    verified_clickable=False,
                    within_display=is_within_display(bounds, width, height),
                )
            )
    for el in hierarchy_elements:
        if el.source != "hierarchy" or not el.clickable or el.bounds is None:
            continue
        if is_sensitive_text(el.label):
            continue
        bounds = _valid_bounds(el.bounds, width, height)
        if bounds is None:
            continue
        candidates.append(
            VisualElement(
                label=el.label,
                bounds=bounds,
                source="uiautomator",
                verified_clickable=True,
                within_display=is_within_display(bounds, width, height),
            )
        )
    texts = texts[:max_results]
    verified = [c for c in candidates if c.verified_clickable]
    unverified = [c for c in candidates if not c.verified_clickable]
    candidates = (verified + unverified)[:max_results]
    status = "available" if texts else "empty"
    limitations = [UNVERIFIED_LIMITATION]
    if status == "empty":
        limitations.append("OCR ran but detected no usable text")
    return VisualObservation(
        status=status,
        width=width,
        height=height,
        texts=texts,
        candidates=candidates,
        limitations=limitations,
    )


def observe_visual(
    image_path: str | Path,
    hierarchy_elements: Sequence[UiElement] = (),
    *,
    width: int | None = None,
    height: int | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_results: int = DEFAULT_MAX_VISUAL_RESULTS,
    timeout: float = 30.0,
) -> VisualObservation:
    """OCR a saved screenshot -> VisualObservation; never raises OcrError."""
    try:
        ocr_elements = run_ocr(
            image_path, min_confidence=min_confidence, timeout=timeout
        )
    except OcrError:
        return VisualObservation(
            status="unavailable",
            width=width,
            height=height,
            limitations=[
                (
                    "OCR unavailable (Tesseract missing or failed); "
                    "hierarchy observation continues unchanged"
                ),
                UNVERIFIED_LIMITATION,
            ],
        )
    return build_visual_observation(
        ocr_elements,
        hierarchy_elements,
        width=width,
        height=height,
        max_results=max_results,
        min_confidence=min_confidence,
    )


def build_visual_from_screenshot(
    image_path: str | Path,
    hierarchy_elements: Sequence[UiElement] = (),
    *,
    width: int | None = None,
    height: int | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_results: int | None = None,
    ocr_elements: Sequence[OcrElement] | None = None,
) -> VisualObservation:
    """Visual observation for an already-captured screenshot.

    Reuses pre-fetched ``ocr_elements`` when given (legacy ``ocr=True``
    path, errors already propagated there); otherwise runs OCR via
    :func:`observe_visual`, which degrades gracefully to unavailable.
    """
    if ocr_elements is not None:
        return build_visual_observation(
            ocr_elements,
            hierarchy_elements,
            width=width,
            height=height,
            max_results=max_results or DEFAULT_MAX_VISUAL_RESULTS,
            min_confidence=min_confidence,
        )
    return observe_visual(
        image_path,
        hierarchy_elements,
        width=width,
        height=height,
        min_confidence=min_confidence,
        max_results=max_results or DEFAULT_MAX_VISUAL_RESULTS,
    )
