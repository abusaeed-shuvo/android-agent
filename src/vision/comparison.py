#!/usr/bin/env python3
"""Screenshot comparison with OpenCV.

A changed screenshot means the screen *looks* different; it does NOT prove
an action succeeded. Works on saved files — no device required.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

DEFAULT_PIXEL_THRESHOLD = 8
DEFAULT_CHANGE_THRESHOLD_PCT = 0.1


class ComparisonError(RuntimeError):
    """A screenshot is missing or cannot be decoded."""


class ScreenshotComparison(BaseModel):
    changed: bool
    changed_pixel_percentage: float
    mean_absolute_difference: float
    width: int | None = None
    height: int | None = None
    other_width: int | None = None
    other_height: int | None = None
    same_dimensions: bool = True
    compared: bool = True


def _load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise ComparisonError(f"Screenshot not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ComparisonError(f"Could not decode image file: {path}")
    return image


def compare_images(
    before: str | Path,
    after: str | Path,
    *,
    pixel_threshold: int = DEFAULT_PIXEL_THRESHOLD,
    change_threshold_pct: float = DEFAULT_CHANGE_THRESHOLD_PCT,
) -> ScreenshotComparison:
    """Compare two saved screenshots.

    ``pixel_threshold`` ignores per-pixel noise at/below that intensity
    difference. ``changed`` is True when the percentage of pixels differing
    by more than the threshold reaches ``change_threshold_pct``.

    Differing dimensions are reported (``compared=False``) rather than
    silently resized, so results are never computed on fabricated pixels.
    """
    if not (0 <= pixel_threshold <= 255):
        raise ValueError(f"pixel_threshold must be 0..255, got {pixel_threshold}")
    if not (0.0 <= change_threshold_pct <= 100.0):
        raise ValueError(
            f"change_threshold_pct must be 0..100, got {change_threshold_pct}"
        )
    first = _load_image(before)
    second = _load_image(after)
    h1, w1 = first.shape[:2]
    h2, w2 = second.shape[:2]
    if first.shape != second.shape:
        return ScreenshotComparison(
            changed=False,
            changed_pixel_percentage=0.0,
            mean_absolute_difference=0.0,
            width=w1,
            height=h1,
            other_width=w2,
            other_height=h2,
            same_dimensions=False,
            compared=False,
        )
    diff = cv2.absdiff(first, second)
    mean_diff = float(diff.mean()) if diff.size else 0.0
    changed_mask = (
        np.any(diff > pixel_threshold, axis=2)
        if diff.ndim == 3
        else (diff > pixel_threshold)
    )
    total = changed_mask.size
    pct = (float(changed_mask.sum()) / total * 100.0) if total else 0.0
    return ScreenshotComparison(
        changed=pct >= change_threshold_pct,
        changed_pixel_percentage=pct,
        mean_absolute_difference=mean_diff,
        width=w1,
        height=h1,
        other_width=w2,
        other_height=h2,
        same_dimensions=True,
        compared=True,
    )
