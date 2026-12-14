#!/usr/bin/env python3

import argparse
import subprocess
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCREENSHOTS = ROOT / "screenshots"


def capture_screen(output=None):
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)

    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = SCREENSHOTS / f"screen-{timestamp}.png"
    else:
        output = Path(output)

    result = subprocess.run(
        ["adb", "exec-out", "screencap", "-p"],
        capture_output=True,
        check=True,
    )

    if not result.stdout.startswith(b"\x89PNG"):
        raise RuntimeError("ADB did not return a valid PNG image")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(result.stdout)

    print(f"Screenshot saved: {output}")
    print(f"Image size: {len(result.stdout):,} bytes")

    return output


def get_device_info():
    commands = {
        "model": "ro.product.model",
        "android": "ro.build.version.release",
    }

    for label, prop in commands.items():
        result = subprocess.run(
            ["adb", "shell", "getprop", prop],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"{label}: {result.stdout.strip()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="Custom screenshot path")
    parser.add_argument("--info", action="store_true")
    args = parser.parse_args()

    if args.info:
        get_device_info()

    capture_screen(args.output)
