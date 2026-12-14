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
    is_sensitive_text,
    merge_elements,
)
from vision.ocr import OcrError, run_ocr
from vision.vision_provider import (
    VisionProvider,
    VisionProviderError,
    analyze_screenshot_file,
    vision_result_to_visual_elements,
)
from vision.visual import DEFAULT_MAX_VISUAL_RESULTS, _iou, build_visual_from_screenshot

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


def _apply_vision(
    visual_obs, path, width, height, provider, task_hint="", max_results=None
):
    """Merge optional vision result into visual_obs; degrade on any error."""
    cap = max_results or DEFAULT_MAX_VISUAL_RESULTS
    if provider is None:
        return visual_obs
    try:
        result = analyze_screenshot_file(
            provider, path, width=width, height=height, task_hint=task_hint
        )
    except VisionProviderError as exc:
        visual_obs.vision_status = "unavailable"
        visual_obs.limitations.append(
            f"vision model unavailable ({exc.kind}: {exc}); hierarchy/OCR unchanged"
        )
        visual_obs.screenshot_sha256 = ""
        return visual_obs
    except Exception as exc:  # noqa: BLE001 - provider must never break observation
        visual_obs.vision_status = "unavailable"
        visual_obs.limitations.append(
            f"vision model error ({type(exc).__name__}); hierarchy/OCR unchanged"
        )
        return visual_obs
    visual_obs.vision_status = (
        "empty"
        if (result.ambiguous or not result.candidates) and not result.screen_description
        else "available"
    )
    visual_obs.screen_description = result.screen_description[:500]
    visual_obs.visible_text = [
        t for t in result.visible_text if not is_sensitive_text(t)
    ][:20]
    visual_obs.target_visible = result.target_visible
    visual_obs.ambiguous = result.ambiguous
    visual_obs.uncertainties = list(result.uncertainties)[:10]
    visual_obs.screenshot_sha256 = result.screenshot_sha256
    if result.ambiguous:
        visual_obs.limitations.append(
            "vision model reported ambiguous screen; no vision candidates accepted"
        )
        return visual_obs
    existing = list(visual_obs.candidates)
    added = []
    for cand in vision_result_to_visual_elements(result):
        if is_sensitive_text(cand.label) or cand.bounds is None:
            continue
        dup = any(
            e.bounds is not None
            and _iou(cand.bounds, e.bounds) >= 0.5
            and cand.label.strip().lower() == e.label.strip().lower()
            for e in existing + added
        )
        same_centre_verified = any(
            e.verified_clickable
            and e.bounds is not None
            and e.bounds.center_x == cand.bounds.center_x
            and e.bounds.center_y == cand.bounds.center_y
            for e in existing
        )
        if dup or same_centre_verified:
            continue
        added.append(cand)
    verified = [c for c in visual_obs.candidates if c.verified_clickable]
    unverified = [c for c in visual_obs.candidates if not c.verified_clickable]
    visual_obs.candidates = (verified + unverified + added)[:cap]
    visual_obs.limitations.append(
        "vision-model candidates are unverified suggestions requiring explicit one-time human approval; never auto-tapped"
    )
    return visual_obs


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
    visual: bool = False,
    max_ocr_results: int | None = None,
    vision_provider: VisionProvider | None = None,
    vision_task_hint: str = "",
) -> ScreenObservation:
    """Capture a screenshot and build a unified observation.

    Observation only — this never taps, swipes, types, or navigates. Device
    info is fetched best-effort (``get_device_info`` tolerates failures);
    hierarchy/OCR results degrade to empty lists only when not requested.

    Phase 5: ``visual=True`` implies OCR extraction and additionally
    populates ``ScreenObservation.visual``. In the visual path OCR failure
    degrades to ``visual.status="unavailable"`` instead of crashing.
    Direct ``ocr=True`` (legacy) behaviour is unchanged: OcrError propagates.
    """
    active = client or _default_client(serial, timeout)
    path = capture_screen(output, client=active, quiet=quiet)
    info = active.get_device_info()
    hierarchy_elements: list[UiElement] = []
    hierarchy_error: str | None = None
    if hierarchy:
        try:
            hierarchy_elements = capture_hierarchy(
                active, width=info.width, height=info.height
            )
        except HierarchyError as exc:
            if not visual:
                raise
            # Phase 5 visual mode: a transient uiautomator failure must not
            # destroy OCR observation (sparse/Unity screens). Degrade to an
            # OCR-only observation and record the limitation below.
            hierarchy_error = str(exc)
    img_w, img_h = _image_size(path)
    visual_obs = None
    ocr_elements: list[OcrElement] = []
    if visual:
        if ocr:
            ocr_elements = run_ocr(path, min_confidence=min_ocr_confidence)
        visual_obs = build_visual_from_screenshot(
            path,
            hierarchy_elements,
            width=img_w if img_w is not None else info.width,
            height=img_h if img_h is not None else info.height,
            min_confidence=min_ocr_confidence,
            max_results=max_ocr_results,
            ocr_elements=ocr_elements if ocr else None,
        )
        if not ocr:
            ocr_elements = [
                OcrElement(text=t.text, confidence=t.confidence, bounds=t.bounds)
                for t in visual_obs.texts
            ]
        if hierarchy_error is not None:
            visual_obs.limitations.append(
                f"hierarchy unavailable ({hierarchy_error}); OCR-only observation"
            )
        if vision_provider is not None:
            visual_obs = _apply_vision(
                visual_obs,
                path,
                img_w if img_w is not None else info.width,
                img_h if img_h is not None else info.height,
                vision_provider,
                task_hint=vision_task_hint,
                max_results=max_ocr_results,
            )
    elif ocr:
        ocr_elements = run_ocr(path, min_confidence=min_ocr_confidence)
    if max_ocr_results is not None and max_ocr_results > 0:
        ocr_elements = ocr_elements[:max_ocr_results]
    return ScreenObservation.now(
        device=device_summary(info),
        screenshot=ScreenshotInfo(path=str(path), width=img_w, height=img_h),
        elements=merge_elements(hierarchy_elements, ocr_elements),
        ocr=ocr_elements,
        visual=visual_obs,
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
        "--visual",
        action="store_true",
        help="also build Phase-5 visual observation (OCR texts + unverified "
        "candidates; OCR failure degrades gracefully, never crashes)",
    )
    parser.add_argument(
        "--max-ocr-results",
        type=int,
        default=None,
        help="cap OCR/visual results (default: visual cap 50)",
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
        if args.hierarchy or args.ocr or args.visual or args.json:
            observation = observe_screen(
                args.output,
                client=client,
                hierarchy=args.hierarchy,
                ocr=args.ocr,
                min_ocr_confidence=args.min_ocr_confidence,
                visual=args.visual,
                max_ocr_results=args.max_ocr_results,
                quiet=args.json,
            )
            if args.json:
                print(observation.to_json())
            else:
                print(f"elements: {len(observation.elements)}")
                print(f"ocr results: {len(observation.ocr)}")
                if observation.visual is not None:
                    v = observation.visual
                    print(f"visual status: {v.status}")
                    print(
                        f"visual unverified candidates: {len(v.unverified_candidates)}"
                    )
                    print(f"visual verified candidates: {len(v.verified_candidates)}")
                    for lim in v.limitations:
                        print(f"visual limitation: {lim}")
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
