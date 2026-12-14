
#!/usr/bin/env python3

import argparse
import subprocess
from dataclasses import dataclass


@dataclass
class Device:
    width: int = 1080
    height: int = 2400


class ADBController:
    def __init__(self, dry_run=True):
        self.dry_run = dry_run
        self.device = Device()

    def execute(self, command):
        print(f"[{'DRY RUN' if self.dry_run else 'EXECUTE'}] {command}")

        if self.dry_run:
            return None

        return subprocess.run(
            ["adb", "shell", *command],
            check=True,
            capture_output=True,
            text=True,
        )

    def tap(self, x, y):
        self._validate(x, y)
        return self.execute(["input", "tap", str(x), str(y)])

    def swipe(self, x1, y1, x2, y2, duration=300):
        self._validate(x1, y1)
        self._validate(x2, y2)

        return self.execute([
            "input", "swipe",
            str(x1), str(y1),
            str(x2), str(y2),
            str(duration),
        ])

    def text(self, value):
        return self.execute(["input", "text", value])

    def key(self, keycode):
        allowed = {"BACK", "HOME", "ENTER", "APP_SWITCH"}
        if keycode not in allowed:
            raise ValueError(f"Unsupported key: {keycode}")

        return self.execute(["input", "keyevent", keycode])

    def _validate(self, x, y):
        if not (0 <= x < self.device.width):
            raise ValueError(f"Invalid X coordinate: {x}")

        if not (0 <= y < self.device.height):
            raise ValueError(f"Invalid Y coordinate: {y}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--tap", nargs=2, type=int)
    parser.add_argument("--swipe", nargs=4, type=int)
    parser.add_argument("--key", choices=[
        "BACK", "HOME", "ENTER", "APP_SWITCH"
    ])

    args = parser.parse_args()
    controller = ADBController(dry_run=not args.execute)

    if args.tap:
        controller.tap(*args.tap)
    elif args.swipe:
        controller.swipe(*args.swipe)
    elif args.key:
        controller.key(args.key)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
