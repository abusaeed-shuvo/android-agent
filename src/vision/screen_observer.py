#!/usr/bin/env python3
"""Screenshot observer: capture screenshots and report device info via ADB."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from device.adb import DEFAULT_TIMEOUT_SECONDS, AdbClient, AdbError, DeviceInfo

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
) -> Path:
    """Capture a PNG screenshot (timestamped under ``screenshots/`` by default)."""
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = SCREENSHOTS / f"screen-{timestamp}.png"
    else:
        path = Path(output)
    data = (client or _default_client(serial, timeout)).capture_screenshot_png()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"Screenshot saved: {path}")
    print(f"Image size: {len(data):,} bytes")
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
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    client = _default_client(args.serial, args.timeout)
    try:
        if args.info:
            get_device_info(client=client)
        capture_screen(args.output, client=client)
    except (AdbError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
