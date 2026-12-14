#!/usr/bin/env python3
"""ADB input controller: tap, swipe, text, and key events.

Dry-run is the default; real actions require ``--execute``. Display size is
detected via ``wm size`` when executing; in dry-run it comes from
``--width/--height`` or ``DeviceInfo`` so no phone is needed to preview.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from device.adb import DEFAULT_TIMEOUT_SECONDS, AdbClient, AdbError, DeviceInfo

ALLOWED_KEYS = frozenset({"BACK", "HOME", "ENTER", "APP_SWITCH"})
DEFAULT_SWIPE_DURATION_MS = 300
MAX_SWIPE_DURATION_MS = 60_000


@dataclass
class Device:
    """Display bounds used for coordinate validation (kept for compatibility)."""

    width: int = 1080
    height: int = 2400

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid display size: {self.width}x{self.height}")


def escape_input_text(value: str) -> str:
    """Escape text for Android's ``input text`` command.

    ``%s`` means space and ``%`` introduces an escape on-device, and the text
    travels through the device shell: spaces -> ``%s``, ``%`` -> ``%%``,
    shell metacharacters are backslash-escaped. Newlines are rejected
    (``input text`` cannot type them; use a ``ENTER`` key event instead).
    """
    if "\n" in value or "\r" in value:
        raise ValueError(
            "Text input cannot contain newlines; use ENTER key event instead"
        )
    escaped = value.replace("%", "%%").replace(" ", "%s")
    for char in ("\\", '"', "'", "`", "$", ";", "&", "|", "<", ">", "(", ")"):
        escaped = escaped.replace(char, f"\\{char}")
    return escaped


def validate_swipe_duration(duration: int) -> int:
    if isinstance(duration, bool) or not isinstance(duration, int):
        raise TypeError(
            f"Swipe duration must be an integer number of ms, got {duration!r}"
        )
    if not (0 <= duration <= MAX_SWIPE_DURATION_MS):
        raise ValueError(
            f"Invalid swipe duration: {duration} (expected 0..{MAX_SWIPE_DURATION_MS} ms)"
        )
    return duration


class ADBController:
    """Wrap ``adb shell input ...`` with validation and a dry-run switch."""

    def __init__(
        self,
        dry_run: bool = True,
        device: Device | None = None,
        *,
        serial: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: AdbClient | None = None,
    ) -> None:
        self.dry_run = dry_run
        self.device = device or Device()
        self.client = client or AdbClient(serial=serial, timeout=timeout)

    def detect_display_size(self) -> tuple[int, int]:
        """Detect the real display size and update validation bounds."""
        width, height = self.client.get_display_size()
        self.device = Device(width=width, height=height)
        return width, height

    def refresh_device_info(self) -> DeviceInfo:
        info = self.client.get_device_info()
        if info.has_display_size:
            assert info.width is not None and info.height is not None
            self.device = Device(width=info.width, height=info.height)
        return info

    def ensure_ready(self) -> str:
        """Check ADB/device presence and refresh bounds from the device."""
        serial = self.client.ensure_device_available()
        self.detect_display_size()
        return serial

    def build_shell_command(self, command: list[str]) -> list[str]:
        return self.client.shell_command(*command)

    def execute(self, command: list[str]) -> str | None:
        """Print the command; run it exactly once unless dry-running (no retries)."""
        full_command = self.build_shell_command(command)
        print(f"[{'DRY RUN' if self.dry_run else 'EXECUTE'}] {full_command}")
        if self.dry_run:
            return None
        return self.client.shell(*command)

    def tap(self, x: int, y: int) -> str | None:
        self._validate(x, y)
        return self.execute(["input", "tap", str(x), str(y)])

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: int = DEFAULT_SWIPE_DURATION_MS,
    ) -> str | None:
        self._validate(x1, y1)
        self._validate(x2, y2)
        validate_swipe_duration(duration)
        return self.execute(
            ["input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration)]
        )

    def text(self, value: str) -> str | None:
        if not isinstance(value, str) or not value:
            raise ValueError("Text input must be a non-empty string")
        return self.execute(["input", "text", escape_input_text(value)])

    def key(self, keycode: str) -> str | None:
        if keycode not in ALLOWED_KEYS:
            raise ValueError(
                f"Unsupported key: {keycode} (allowed: {', '.join(sorted(ALLOWED_KEYS))})"
            )
        return self.execute(["input", "keyevent", keycode])

    def _validate(self, x: int, y: int) -> None:
        for name, value in (("X", x), ("Y", y)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Invalid {name} coordinate: {value!r} (expected int)")
        if not (0 <= x < self.device.width):
            raise ValueError(
                f"Invalid X coordinate: {x} (display width {self.device.width})"
            )
        if not (0 <= y < self.device.height):
            raise ValueError(
                f"Invalid Y coordinate: {y} (display height {self.device.height})"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ADB input controller (dry-run by default)"
    )
    parser.add_argument(
        "--execute", action="store_true", help="actually run ADB (default: dry-run)"
    )
    parser.add_argument("--serial", help="ADB device serial for multi-device setups")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="ADB timeout in seconds",
    )
    parser.add_argument(
        "--width", type=int, help="display width for dry-run validation"
    )
    parser.add_argument(
        "--height", type=int, help="display height for dry-run validation"
    )
    parser.add_argument("--tap", nargs=2, type=int, metavar=("X", "Y"))
    parser.add_argument("--swipe", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument(
        "--swipe-duration",
        type=int,
        default=DEFAULT_SWIPE_DURATION_MS,
        help="swipe duration in ms",
    )
    parser.add_argument(
        "--text", help="text to type (spaces/specials escaped for `input text`)"
    )
    parser.add_argument("--key", choices=sorted(ALLOWED_KEYS))
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    device = None
    if args.width is not None or args.height is not None:
        device = Device(width=args.width or 1080, height=args.height or 2400)
    try:
        controller = ADBController(
            dry_run=not args.execute,
            device=device,
            serial=args.serial,
            timeout=args.timeout,
        )
        if args.execute and (args.tap or args.swipe or args.text or args.key):
            controller.ensure_ready()
        if args.tap:
            controller.tap(*args.tap)
        elif args.swipe:
            controller.swipe(*args.swipe, duration=args.swipe_duration)
        elif args.text:
            controller.text(args.text)
        elif args.key:
            controller.key(args.key)
        else:
            parser.print_help()
    except (AdbError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
