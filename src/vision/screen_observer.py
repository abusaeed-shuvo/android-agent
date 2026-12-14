#!/usr/bin/env python3
"""Screenshot observer: capture screenshots and report device info via ADB."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from device.adb import DEFAULT_TIMEOUT_SECONDS, AdbClient, AdbError, DeviceInfo
from vision.comparison import (
    DEFAULT_CHANGE_THRESHOLD_PCT,
    DEFAULT_PIXEL_THRESHOLD,
    ComparisonError,
    compare_images,
)
from vision.hierarchy import HierarchyError, capture_hierarchy
from vision.models import (
    DeviceSummary,
    OcrElement,
    ScreenObservation,
    ScreenshotInfo,
    UiElement,
    merge_elements,
)
from vision.ocr import OcrError, run_ocr

ROOT = Path(__file__).resolve().parents[2]
SCREENSHOTS = ROOT / "screenshots"


def _default_client(
    serial: str | None = None, timeout: float = DEFAULT_TIMEOUT_SECONDS
) -> AdbClient:
    return AdbClient(serial=serial, timeout=timeout)


def capture_screen(
    output: str | Path | None = None,
    *,
    client: AdbClient | None = None,
    serial: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    quiet: bool = False,
) -> Path:
    """Capture a PNG screenshot (timestamped under ``screenshots/`` by default).

    With ``quiet=True`` progress lines go to stderr so stdout stays clean
    (e.g. for ``--json`` output).
    """
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = SCREENSHOTS / f"screen-{timestamp}.png"
    else:
        path = Path(output)
    data = (client or _default_client(serial, timeout)).capture_screenshot_png()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    stream = sys.stderr if quiet else sys.stdout
    print(f"Screenshot saved: {path}", file=stream)
    print(f"Image size: {len(data):,} bytes", file=stream)
    return path


def get_device_info(
    *,
    client: AdbClient | None = None,
    serial: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> DeviceInfo:
    """Return device info; ``--info`` CLI output keeps the old labels."""
    info = (client or _default_client(serial, timeout)).get_device_info()
    print(f"model: {info.model or ''}")
    print(f"android: {info.android_version or ''}")
    if info.has_display_size:
        print(f"display: {info.width}x{info.height}")
    return info


def _image_size(path: Path) -> tuple[int | None, int | None]:
    """Best-effort (width, height) of a saved screenshot; (None, None) on error."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            return image.size
    except (OSError, ValueError):
        return None, None


def device_summary(info: DeviceInfo) -> DeviceSummary:
    return DeviceSummary(
        model=info.model,
        android_version=info.android_version,
        width=info.width,
        height=info.height,
        serial=info.serial,
    )


def observe_screen(
    output: str | Path | None = None,
    *,
    client: AdbClient | None = None,
    serial: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    hierarchy: bool = False,
    ocr: bool = False,
    min_ocr_confidence: float = 0.0,
    quiet: bool = False,
) -> ScreenObservation:
    """Capture a screenshot and build a unified observation.

    Observation only — this never taps, swipes, types, or navigates. Device
    info is fetched best-effort (``get_device_info`` tolerates failures);
    hierarchy/OCR results degrade to empty lists only when not requested.
    """
    active = client or _default_client(serial, timeout)
    path = capture_screen(output, client=active, quiet=quiet)
    info = active.get_device_info()
    hierarchy_elements: list[UiElement] = []
    if hierarchy:
        hierarchy_elements = capture_hierarchy(
            active, width=info.width, height=info.height
        )
    ocr_elements: list[OcrElement] = []
    if ocr:
        ocr_elements = run_ocr(path, min_confidence=min_ocr_confidence)
    img_w, img_h = _image_size(path)
    return ScreenObservation.now(
        device=device_summary(info),
        screenshot=ScreenshotInfo(path=str(path), width=img_w, height=img_h),
        elements=merge_elements(hierarchy_elements, ocr_elements),
        ocr=ocr_elements,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Android screen observer")
    parser.add_argument("--output", help="Custom screenshot path")
    parser.add_argument(
        "--info",
        action="store_true",
        help="print device info (model, Android version, display size)",
    )
    parser.add_argument("--serial", help="ADB device serial for multi-device setups")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="ADB timeout in seconds",
    )
    parser.add_argument(
        "--hierarchy",
        action="store_true",
        help="include UI hierarchy elements (uiautomator dump) in the observation",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="run Tesseract OCR on the captured screenshot (requires tesseract)",
    )
    parser.add_argument(
        "--min-ocr-confidence",
        type=float,
        default=0.0,
        help="minimum OCR confidence 0..1 (default: 0.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the unified screen observation as JSON to stdout",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BEFORE", "AFTER"),
        help="offline: compare two saved screenshots and report visual change",
    )
    parser.add_argument(
        "--compare-threshold",
        type=int,
        default=DEFAULT_PIXEL_THRESHOLD,
        help="per-pixel noise threshold for --compare (default: %(default)s)",
    )
    parser.add_argument(
        "--change-threshold",
        type=float,
        default=DEFAULT_CHANGE_THRESHOLD_PCT,
        help="%% of changed pixels needed to report a change (default: %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.compare:
            # Offline mode: no device is contacted.
            result = compare_images(
                args.compare[0],
                args.compare[1],
                pixel_threshold=args.compare_threshold,
                change_threshold_pct=args.change_threshold,
            )
            if args.json:
                print(result.model_dump_json(indent=2))
            else:
                print(f"changed: {result.changed}")
                print(f"changed pixels: {result.changed_pixel_percentage:.2f}%")
                print(
                    f"mean absolute difference: {result.mean_absolute_difference:.2f}"
                )
                if result.width is not None:
                    print(f"size: {result.width}x{result.height}")
                if not result.same_dimensions:
                    print(
                        "warning: image dimensions differ "
                        f"({result.width}x{result.height} vs "
                        f"{result.other_width}x{result.other_height}); "
                        "not compared"
                    )
                print(
                    "note: a changed screenshot only indicates a visual "
                    "change, not that an action succeeded"
                )
            return
        client = _default_client(args.serial, args.timeout)
        if args.hierarchy or args.ocr or args.json:
            observation = observe_screen(
                args.output,
                client=client,
                hierarchy=args.hierarchy,
                ocr=args.ocr,
                min_ocr_confidence=args.min_ocr_confidence,
                quiet=args.json,
            )
            if args.json:
                print(observation.to_json())
            else:
                print(f"elements: {len(observation.elements)}")
                print(f"ocr results: {len(observation.ocr)}")
            return
        if args.info:
            get_device_info(client=client)
        capture_screen(args.output, client=client)
    except (
        AdbError,
        HierarchyError,
        ComparisonError,
        OcrError,
        RuntimeError,
        OSError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
