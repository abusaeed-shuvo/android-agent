# android-agent

A lightweight, local Android visual computer-use agent.

`android-agent` uses [ADB (Android Debug Bridge)](https://developer.android.com/tools/adb)
to communicate with a connected Android phone: it captures screenshots, reads basic
device information, and performs touch and navigation actions such as taps, swipes,
text input, and key events.

The longer-term goal is an assistant that can understand what is on the phone's
screen, interpret natural-language instructions, act on them, and verify the result.
That intelligence layer does not exist yet — see [Current capabilities](#current-capabilities)
and the [Roadmap](ROADMAP.md) for an honest picture of what is implemented today.

> **Status:** work in progress. This project is an early foundation, not a
> production-ready tool.

## Overview and motivation

Automating Android tasks from a computer usually means scripting raw ADB commands by
hand: remembering coordinates, parsing `screencap` output, and checking that each
step actually did what you expected. This project aims to grow into a small,
local-first foundation for visual computer use on Android:

1. **Observe** the device (screenshot, device info).
2. **Act** on it (tap, swipe, text, key events) — safely, with a dry-run mode.
3. **Understand** the screen (planned).
4. **Reason and verify** (planned).

Everything runs locally against your own device over a USB ADB connection.

## Current capabilities

| Capability | Status | Notes |
| --- | --- | --- |
| Screenshot capture | ✅ Implemented | `adb exec-out screencap -p`, PNG validation, timestamped files in `screenshots/` |
| Device info | ✅ Implemented | Model and Android version via `getprop` |
| Tap / swipe | ✅ Implemented | With coordinate bounds checking |
| Text input | ✅ In code | `ADBController.text()` exists; no CLI flag yet |
| Key events | ✅ Implemented | `BACK`, `HOME`, `ENTER`, `APP_SWITCH` only |
| Dry-run mode | ✅ Implemented | Default; prints the command instead of running it |
| Display resolution | ⚠️ Partial | Hardcoded to 1080×2400 in `Device`; not detected from the device yet |
| Action logging | ⚠️ Partial | Actions are printed to stdout; no log files or structured logging yet |
| OCR / screen understanding | ❌ Planned | See [Roadmap](ROADMAP.md), Phase 2 |
| Natural-language agent loop | ❌ Planned | See [Roadmap](ROADMAP.md), Phase 3 |
| AI / vision-language models | ❌ Planned | See [Roadmap](ROADMAP.md), Phase 4 |

## Architecture

```text
┌─────────────────────────────┐     adb      ┌──────────────────┐
│ src/vision/screen_observer  │ ───────────▶ │ Android device   │
│  screenshot + device info   │              │                  │
├─────────────────────────────┤     adb      │  input tap/swipe │
│ src/control/adb_controller  │ ───────────▶ │  text / keyevent │
│  actions, dry-run, checks   │              └──────────────────┘
└─────────────────────────────┘
        src/agent/  (empty — agent loop planned)
```

- `src/vision/screen_observer.py` — captures screenshots with
  `adb exec-out screencap -p`, validates that the result is a PNG, saves it
  (timestamped by default), and prints device model/Android version on request.
- `src/control/adb_controller.py` — wraps `adb shell input ...` behind a small
  `ADBController` class with `tap()`, `swipe()`, `text()`, and `key()` methods,
  coordinate validation, and a dry-run/`--execute` safety switch.
- `src/agent/` — reserved for the future observation → planning → action →
  verification loop. Currently empty.

## Project structure

```text
.
├── pyproject.toml                  # Project metadata and dependencies (uv)
├── uv.lock                         # Locked dependency versions (commit this)
├── .python-version                 # Python 3.13
├── README.md
├── ROADMAP.md                      # Planned development phases
├── CHANGELOG.md
├── CONTRIBUTING.md
├── SECURITY.md
├── CODE_OF_CONDUCT.md
├── LICENSE                         # MIT
├── src/
│   ├── control/
│   │   └── adb_controller.py       # Tap, swipe, text, key events (dry-run default)
│   ├── vision/
│   │   └── screen_observer.py      # Screenshot capture and device info
│   └── agent/                      # Empty — reserved for the agent loop
├── tests/                          # Empty — first tests welcome
├── screenshots/                    # Captured screenshots (git-ignored, .gitkeep only)
└── logs/                           # Runtime logs (git-ignored, .gitkeep only)
```

## Requirements and prerequisites

- **Python 3.13** (see `.python-version`; [uv](https://docs.astral.sh/uv/) can install it for you)
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** for environment and dependency management
- **Android platform-tools** on your `PATH`, providing `adb`:
  - Linux: `sudo apt install adb` (Debian/Ubuntu) or download platform-tools from Google
  - macOS: `brew install android-platform-tools`
  - Windows: download [platform-tools](https://developer.android.com/tools/releases/platform-tools) from Google
- **An Android device** with USB debugging enabled — or an Android emulator with ADB access

Runtime dependencies declared in `pyproject.toml` (`numpy`, `opencv-python`,
`pillow`, `pydantic`) are intended for the planned vision work and are not imported
by the current code yet.

## Installation

```bash
git clone <this-repository-url>
cd android-agent
uv sync
```

`uv sync` creates a local `.venv` from `uv.lock` (including the dev tools `pytest`
and `ruff` from the `dev` dependency group).

## Android setup

1. On the phone, open **Settings → About phone** and tap **Build number** seven
   times to enable Developer options.
2. Open **Settings → System → Developer options** and enable **USB debugging**.
   (Exact menu wording varies by manufacturer/Android version.)
3. Connect the phone by USB and unlock it.
4. Accept the **Allow USB debugging?** prompt on the phone — tick *Always allow
   from this computer* if you want to skip it next time.

### Verify the connected device

```bash
adb devices
```

You should see your device listed with the state `device`:

```text
List of devices attached
<serial>    device
```

- `unauthorized` → unlock the phone and accept the debugging prompt (step 4 above).
- Empty list → check the USB cable/connection, then try `adb kill-server && adb start-server`.

You can also confirm what the project itself sees:

```bash
uv run python src/vision/screen_observer.py --info --output screenshots/current.png
```

This prints the device model and Android version, then captures a screenshot.

## Usage

### Capture a screenshot

```bash
# Timestamped file under screenshots/, e.g. screenshots/screen-20261215-120000.png
uv run python src/vision/screen_observer.py

# Custom output path
uv run python src/vision/screen_observer.py --output screenshots/current.png

# Device info first, then a screenshot
uv run python src/vision/screen_observer.py --info
```

### Dry-run mode (safe — nothing is sent to the phone)

```bash
uv run python src/control/adb_controller.py --tap 540 1200
# [DRY RUN] ['input', 'tap', '540', '1200']

uv run python src/control/adb_controller.py --swipe 200 1800 200 600
# [DRY RUN] ['input', 'swipe', '200', '1800', '200', '600', '300']

uv run python src/control/adb_controller.py --key HOME
# [DRY RUN] ['input', 'keyevent', 'HOME']
```

Coordinates are validated against the currently assumed 1080×2400 display;
out-of-bounds values raise `ValueError` before anything runs.

### Execute a real action

> ⚠️ **Warning:** adding `--execute` sends real input commands to the connected
> Android device. A tap or swipe acts on whatever is on screen at that moment.
> Always preview the exact command in dry-run mode first, start with harmless
> actions (e.g. `HOME`), and keep the phone unlocked.

```bash
uv run python src/control/adb_controller.py --execute --key HOME
uv run python src/control/adb_controller.py --execute --tap 540 1200
uv run python src/control/adb_controller.py --execute --swipe 200 1800 200 600
```

Running the controller with no action prints its help:

```bash
uv run python src/control/adb_controller.py --help
```

## Configuration

There is currently no configuration file or environment-variable settings.
Behaviour is controlled purely by CLI flags (`--execute`, `--tap`, `--swipe`,
`--key`, `--output`, `--info`) and by defaults in the source:

- display size 1080×2400 (`Device` in `src/control/adb_controller.py`)
- default swipe duration 300 ms
- screenshots directory `screenshots/` (next to the project root)

Configuration management is planned for Phase 5 — see [Roadmap](ROADMAP.md).

## Troubleshooting

| Symptom | Likely cause / fix |
| --- | --- |
| `adb: command not found` | Install platform-tools and make sure `adb` is on your `PATH`; verify with `adb --version` |
| `adb devices` shows `unauthorized` | Unlock the phone and accept the *Allow USB debugging?* prompt |
| `adb devices` is empty | Try another USB cable/port, enable USB debugging, or run `adb kill-server && adb start-server` |
| `RuntimeError: ADB did not return a valid PNG image` | The device/emulator did not return PNG data — check `adb devices` state and retry |
| `ValueError: Invalid X/Y coordinate` | Coordinates must fit the hardcoded 1080×2400 display for now; the screenshot size shows your real resolution |
| `subprocess.CalledProcessError` on `--execute` | The underlying `adb shell` command failed; re-run in dry-run mode to inspect it, then check device state |

## Known limitations

- Display resolution is hardcoded (1080×2400), so coordinate validation is wrong
  on devices with a different resolution.
- Only `BACK`, `HOME`, `ENTER`, and `APP_SWITCH` key events are allowed.
- Text input exists in code (`ADBController.text()`) but has no CLI flag yet, and
  text containing spaces/special characters has not been handled.
- Screenshots are saved but never inspected: no OCR, UI detection, or
  verification of action results yet.
- Output is printed to stdout only — no structured logging, retries, or timeouts.
- `src/agent/` and `tests/` are empty; there is no test suite yet.
- A single attached device is assumed; multi-device `adb -s <serial>` support is
  not implemented.

## Roadmap

Planned phases (directions, not promises or deadlines):

1. **Core foundation** — reliable ADB, device/display detection, screenshot and
   input controls, dry-run, error handling and logging.
2. **Screen understanding** — OCR, UI element identification, coordinate mapping,
   verification.
3. **Agent functionality** — natural-language tasks, observe → plan → act → verify
   loop, safe-action policies, recovery.
4. **AI integration** — lightweight local vision-language models, provider
   abstraction, resource-aware inference.
5. **Usability** — interactive CLI, configuration, better logging/debugging, docs.

See [ROADMAP.md](ROADMAP.md) for details and current progress per item.

## Contributing

Contributions are welcome — especially tests for the existing controller and
observer. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, testing, and
pull-request expectations, and our [Code of Conduct](CODE_OF_CONDUCT.md).
Found a security issue? See [SECURITY.md](SECURITY.md) instead of opening a
public issue.

## License

MIT — see [LICENSE](LICENSE). Copyright © 2026 abusaeed-shuvo.
