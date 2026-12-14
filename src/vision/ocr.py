#!/usr/bin/env python3
"""Optional OCR via the Tesseract executable (subprocess, no heavy deps).

Works on saved screenshot files — no Android device required. Tesseract is
an optional system dependency; this module never installs it automatically.
"""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
from pathlib import Path

from vision.models import Bounds, OcrElement

DEFAULT_TIMEOUT_SECONDS = 30.0
INSTALL_HINT = (
    "Tesseract OCR is not installed. Install it on Linux with:\n"
    "  sudo apt install tesseract-ocr\n"
    "(Debian/Ubuntu; on other distros use your package manager, then "
    "re-run.)"
)


class OcrError(RuntimeError):
    """OCR failed (timeout, non-zero exit, missing input, ...)."""


class TesseractNotInstalledError(OcrError):
    """The ``tesseract`` executable is not on PATH."""


def find_tesseract() -> str | None:
    """Return the tesseract executable path, or None if unavailable."""
    return shutil.which("tesseract")


def _parse_tsv(output: str, min_confidence: float) -> list[OcrElement]:
    """Parse tesseract TSV (word level) into OCR elements."""
    elements: list[OcrElement] = []
    reader = csv.DictReader(io.StringIO(output), delimiter="\t")
    for row in reader:
        try:
            conf = float(row.get("conf") or -1)
        except (ValueError, TypeError):
            continue  # malformed TSV row: skip, never crash observation
        if conf < 0 or conf > 100:  # structural rows conf -1; >100 garbage
            continue
        text = (row.get("text") or "").strip()
        if not text:
            continue
        confidence = conf / 100.0
        if confidence < min_confidence:
            continue
        try:
            left = int(row["left"])
            top = int(row["top"])
            width = int(row["width"])
            height = int(row["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if width < 0 or height < 0 or left < 0 or top < 0:
            continue
        bounds = Bounds(left=left, top=top, right=left + width, bottom=top + height)
        elements.append(OcrElement(text=text, confidence=confidence, bounds=bounds))
    return elements


def run_ocr(
    image_path: str | Path,
    *,
    min_confidence: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    tesseract_path: str | None = None,
) -> list[OcrElement]:
    """OCR a saved image file. Blank/no-text images return an empty list.

    Raises :class:`TesseractNotInstalledError` if tesseract is unavailable,
    :class:`OcrError` for missing input, timeouts, or non-zero exits.
    Recognized text is returned to the caller only — never logged here.
    """
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError(f"min_confidence must be 0..1, got {min_confidence}")
    if timeout <= 0:
        raise ValueError(f"Timeout must be positive, got {timeout}")
    path = Path(image_path)
    if not path.is_file():
        raise OcrError(f"Image not found: {path}")
    executable = tesseract_path or find_tesseract()
    if executable is None:
        raise TesseractNotInstalledError(INSTALL_HINT)
    command = [executable, str(path), "stdout", "--psm", "6", "tsv"]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError as exc:  # binary vanished between check and run
        raise TesseractNotInstalledError(INSTALL_HINT) from exc
    except subprocess.TimeoutExpired as exc:
        raise OcrError(f"Tesseract timed out after {timeout}s") from exc
    if result.returncode != 0:
        detail = (result.stderr or "").strip()
        raise OcrError(
            f"Tesseract failed (exit {result.returncode})"
            + (f": {detail}" if detail else "")
        )
    return _parse_tsv(result.stdout or "", min_confidence)
