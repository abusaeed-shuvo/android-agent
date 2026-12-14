#!/usr/bin/env python3
"""Shared ADB access: device detection, info, and command execution.

Single place that talks to the ``adb`` binary. Commands are argument lists
(never ``shell=True``) and are never silently retried: a repeated tap/text
could duplicate input on the device.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = 10.0
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_SIZE_RE = re.compile(r"(\d+)x(\d+)")


class AdbError(RuntimeError):
    """ADB is missing, timed out, or exited with an error."""


@dataclass(frozen=True)
class DeviceInfo:
    """Reusable snapshot of basic device/display information."""

    model: str | None = None
    android_version: str | None = None
    width: int | None = None
    height: int | None = None
    serial: str | None = None
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def has_display_size(self) -> bool:
        return self.width is not None and self.height is not None


def parse_display_size(output: str) -> tuple[int, int]:
    """Parse ``wm size`` output; prefer ``Override size:`` when present."""
    override: tuple[int, int] | None = None
    physical: tuple[int, int] | None = None
    for line in output.splitlines():
        match = _SIZE_RE.search(line)
        if match is None:
            continue
        size = (int(match.group(1)), int(match.group(2)))
        if "override" in line.lower():
            override = size
        elif physical is None:
            physical = size
    chosen = override or physical
    if chosen is None or chosen[0] <= 0 or chosen[1] <= 0:
        raise AdbError(f"Could not parse display size from ADB output: {output!r}")
    return chosen


def parse_devices(output: str) -> dict[str, str]:
    """Parse ``adb devices`` output into ``{serial: state}``."""
    devices: dict[str, str] = {}
    for line in output.splitlines():
        line = line.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            devices[parts[0]] = parts[1]
    return devices


class AdbClient:
    """Thin, timeout-aware wrapper around the ``adb`` executable."""

    def __init__(
        self,
        serial: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        adb_path: str | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError(f"Timeout must be positive, got {timeout}")
        self.serial = serial
        self.timeout = float(timeout)
        self.adb_path = adb_path or shutil.which("adb") or "adb"

    def base_command(self) -> list[str]:
        command = [self.adb_path]
        if self.serial:
            command += ["-s", self.serial]
        return command

    def shell_command(self, *args: str) -> list[str]:
        return [*self.base_command(), "shell", *args]

    def exec_out_command(self, *args: str) -> list[str]:
        return [*self.base_command(), "exec-out", *args]

    def run(
        self,
        command: list[str],
        *,
        timeout: float | None = None,
        text: bool = True,
    ) -> subprocess.CompletedProcess:
        """Run one ADB command once (never retries); raise AdbError on failure."""
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=text,
                timeout=effective_timeout,
            )
        except FileNotFoundError as exc:
            raise AdbError(
                "adb executable not found; install Android platform-tools "
                "and make sure 'adb' is on your PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(
                f"ADB command timed out after {effective_timeout}s: {' '.join(command)}"
            ) from exc
        if result.returncode != 0:
            detail = (
                (result.stderr or "").strip() if isinstance(result.stderr, str) else ""
            )
            suffix = f"\nADB stderr: {detail}" if detail else ""
            raise AdbError(
                f"ADB command failed (exit {result.returncode}): "
                f"{' '.join(command)}{suffix}"
            )
        return result

    def shell(self, *args: str, timeout: float | None = None) -> str:
        return (
            self.run(self.shell_command(*args), timeout=timeout, text=True).stdout or ""
        )

    def shell_bytes(self, *args: str, timeout: float | None = None) -> bytes:
        return (
            self.run(self.exec_out_command(*args), timeout=timeout, text=False).stdout
            or b""
        )

    def pull(
        self,
        remote_path: str,
        local_path: str,
        *,
        timeout: float | None = None,
    ) -> None:
        """Pull one file from the device (arg-list, timeout-aware, no retry)."""
        self.run(
            [*self.base_command(), "pull", remote_path, local_path],
            timeout=timeout,
            text=True,
        )

    def is_adb_available(self) -> bool:
        return shutil.which(self.adb_path) is not None or Path(self.adb_path).is_file()

    def list_devices(self) -> dict[str, str]:
        if not self.is_adb_available():
            raise AdbError(
                "adb executable not found; install Android platform-tools "
                "and make sure 'adb' is on your PATH"
            )
        return parse_devices(
            self.run([self.adb_path, "devices"], text=True).stdout or ""
        )

    def ensure_device_available(self) -> str:
        """Return the selected/only ready device serial or raise AdbError."""
        devices = self.list_devices()
        if self.serial:
            state = devices.get(self.serial)
            if state is None:
                raise AdbError(
                    f"Device {self.serial!r} not found in 'adb devices': {devices}"
                )
            if state != "device":
                raise AdbError(
                    f"Device {self.serial!r} is in state {state!r} (expected 'device'); "
                    "unlock the phone and accept the USB debugging prompt"
                )
            return self.serial
        ready = [s for s, state in devices.items() if state == "device"]
        if not ready:
            raise AdbError(
                f"No ready Android device found ('adb devices': {devices}); "
                "connect a device with USB debugging enabled"
            )
        if len(ready) > 1:
            raise AdbError(
                f"Multiple devices attached {ready}; select one with --serial"
            )
        return ready[0]

    def get_prop(self, prop: str) -> str | None:
        return self.shell("getprop", prop).strip() or None

    def get_display_size(self) -> tuple[int, int]:
        """Detect display size via ``wm size``."""
        return parse_display_size(self.shell("wm", "size"))

    def get_device_info(self) -> DeviceInfo:
        """Best-effort device info; unavailable fields stay ``None``."""
        from collections.abc import Callable
        from typing import TypeVar

        T = TypeVar("T")

        def _safe(fn: Callable[[], T]) -> T | None:
            try:
                return fn()
            except AdbError:
                return None

        size = _safe(self.get_display_size)
        return DeviceInfo(
            model=_safe(lambda: self.get_prop("ro.product.model")),
            android_version=_safe(lambda: self.get_prop("ro.build.version.release")),
            width=size[0] if size else None,
            height=size[1] if size else None,
            serial=self.serial,
        )

    def capture_screenshot_png(self) -> bytes:
        """Capture a screenshot and validate that it really is a PNG."""
        data = self.shell_bytes("screencap", "-p")
        if not data.startswith(_PNG_MAGIC):
            raise AdbError("ADB did not return a valid PNG image")
        return data
