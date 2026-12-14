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
| Device info | ✅ Implemented | Model, Android version, and display size via `getprop`/`wm size` (`DeviceInfo`) |
| Tap / swipe | ✅ Implemented | Coordinate + swipe-duration validation against the detected display |
| Text input | ✅ Implemented | `--text` CLI flag; spaces/specials escaped for `input text` (see Known limitations) |
| Key events | ✅ Implemented | `BACK`, `HOME`, `ENTER`, `APP_SWITCH` only |
| Dry-run mode | ✅ Implemented | Default; prints the command instead of running it. Real actions require `--execute` |
| Display resolution | ✅ Implemented | Detected with `wm size` (override size preferred); `--width/--height` for dry-run |
| Multi-device | ✅ Implemented | `--serial` on both CLIs (`adb -s <serial>`) |
| Timeouts/errors | ✅ Implemented | Configurable `--timeout` (default 10s); clear `AdbError` messages; no silent retries |
| Tests | ✅ Implemented | `uv run pytest` — mocked ADB, no phone required |
| Action logging | ⚠️ Partial | Agent sessions append redacted JSONL to `logs/agent.jsonl` (git-ignored); controller actions print to stdout |
| UI hierarchy extraction | ✅ Implemented | `uiautomator dump` via ADB; stdlib XML parsing; structured bounds, validated against the detected display |
| OCR | ✅ Implemented (optional) | Tesseract executable via subprocess — system dependency, see [Screen understanding](#screen-understanding-phase-2) |
| Screenshot comparison | ✅ Implemented | OpenCV pixel-diff on two saved files (offline); changed % + mean absolute difference |
| Unified screen observation | ✅ Implemented | `ScreenObservation` JSON (device + screenshot + elements + OCR), hierarchy/OCR de-duplicated with source preserved |
| Coordinate mapping | ✅ Implemented | Bounds → center coordinates, display validation helpers (observation only — never taps) |
| Natural-language agent loop | ⚠️ Implemented (mock planner) | Bounded observe→plan→validate→approve→act→verify in `src/agent/`; deterministic mock planner only — no AI/NLU yet (Phase 4) |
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
        src/agent/  (Phase 3 mock-planner loop)
```

- `src/vision/screen_observer.py` — captures screenshots with
  `adb exec-out screencap -p`, validates that the result is a PNG, saves it
  (timestamped by default), prints device model/Android version on request,
  and builds unified screen observations (`--hierarchy`, `--ocr`, `--json`,
  offline `--compare BEFORE AFTER`).
- `src/vision/hierarchy.py` — captures the Android UI hierarchy with
  `uiautomator dump`, pulls the XML to a temporary file (unique remote path,
  cleaned up on success and on error), and parses it into `UiElement`s.
- `src/vision/ocr.py` — optional OCR: shells out to the **Tesseract**
  executable (argument list, no `shell=True`) and parses its TSV output.
- `src/vision/comparison.py` — OpenCV screenshot comparison: changed-pixel
  percentage and mean absolute difference. A changed screenshot only means
  the screen *looks* different; it does not prove an action succeeded.
- `src/vision/models.py` — Pydantic models (`Bounds`, `UiElement`,
  `OcrElement`, `ScreenObservation`) and coordinate helpers (centers,
  display validation, tap-ready coordinates). Observation only.
- `src/control/adb_controller.py` — wraps `adb shell input ...` behind a small
  `ADBController` class with `tap()`, `swipe()`, `text()`, and `key()` methods,
  coordinate validation, and a dry-run/`--execute` safety switch.
- `src/agent/` — Phase 3 agent loop: models, deterministic mock planner, executor, verifier, bounded loop + CLI (no AI yet) —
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
│   ├── device/adb.py                 # Shared AdbClient: serial, timeouts, DeviceInfo, wm-size parsing
├── src/
│   ├── control/
│   │   └── adb_controller.py       # Tap, swipe, text (`--text`), key events (dry-run default)
│   ├── vision/
│   │   ├── screen_observer.py      # Screenshot capture, device info, unified observation CLI
│   │   ├── hierarchy.py            # uiautomator dump → UiElement parsing
│   │   ├── ocr.py                  # Optional Tesseract OCR (subprocess)
│   │   ├── comparison.py           # OpenCV screenshot diff (offline)
│   │   └── models.py               # Pydantic screen models + coordinate helpers
│   └── agent/                      # Empty — reserved for the agent loop
├── tests/                          # Pytest suite (mocked ADB; no device needed)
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
`pillow`, `pydantic`) are used by the Phase 2 vision code. OCR additionally
needs the **Tesseract** system executable (optional; never installed
automatically):

- Linux: `sudo apt install tesseract-ocr` (Debian/Ubuntu; other distros: use your package manager)
- macOS: `brew install tesseract`
- Windows: install [UB Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and ensure `tesseract` is on `PATH`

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

### Screen understanding (Phase 2)

```bash
# Screenshot + UI hierarchy + device info as JSON (stdout stays pure JSON;
# progress messages go to stderr)
uv run python src/vision/screen_observer.py --hierarchy --json

# Add OCR of the captured screenshot (requires the tesseract executable)
uv run python src/vision/screen_observer.py --hierarchy --ocr --json

# OCR only matters above a confidence floor (0..1)
uv run python src/vision/screen_observer.py --ocr --json --min-ocr-confidence 0.6

# Offline screenshot comparison: two saved files, no device contacted.
# A changed screenshot only means the screen looks different — it does
# NOT prove an action succeeded.
uv run python src/vision/screen_observer.py --compare screenshots/before.png screenshots/after.png
uv run python src/vision/screen_observer.py --compare before.png after.png --json --compare-threshold 8 --change-threshold 0.1
```

The unified `ScreenObservation` JSON contains a timestamp, a device summary,
screenshot path/size, `elements` (hierarchy elements plus non-duplicate OCR
results, each tagged with `source: "hierarchy" | "ocr"`), and the raw `ocr`
list. Hierarchy/OCR de-duplication matches normalized text whose centers are
within ~48 px. Coordinate helpers in `src/vision/models.py` (`bounds_center`,
`validate_coordinates`, `is_within_display`, `tap_coordinates`) map bounds to
tap-ready coordinates **without tapping anything** — Phase 2 is observation
only.

### Dry-run mode (safe — nothing is sent to the phone)

```bash
uv run python src/control/adb_controller.py --tap 540 1200
# [DRY RUN] ['input', 'tap', '540', '1200']

uv run python src/control/adb_controller.py --swipe 200 1800 200 600
# [DRY RUN] ['input', 'swipe', '200', '1800', '200', '600', '300']

uv run python src/control/adb_controller.py --key HOME
# [DRY RUN] ['input', 'keyevent', 'HOME']

uv run python src/control/adb_controller.py --text "hello world"
# spaces are escaped as %s for Android's `input text` command
```

Coordinates are validated against the detected display size (`wm size`, or
`--width/--height` in dry-run); out-of-bounds values raise `ValueError`
before anything runs.

### Execute a real action

> ⚠️ **Warning:** adding `--execute` sends real input commands to the connected
> Android device. A tap or swipe acts on whatever is on screen at that moment.
> Always preview the exact command in dry-run mode first, start with harmless
> actions (e.g. `HOME`), and keep the phone unlocked.

```bash
uv run python src/control/adb_controller.py --execute --key HOME
uv run python src/control/adb_controller.py --execute --tap 540 1200
uv run python src/control/adb_controller.py --execute --swipe 200 1800 200 600
uv run python src/control/adb_controller.py --execute --text "hello world"
uv run python src/control/adb_controller.py --execute --serial <serial> --tap 540 1200
```

With `--execute`, the controller first checks ADB/device availability and
detects the real display size, then runs the action exactly once (no retries).

Running the controller with no action prints its help:

```bash
uv run python src/control/adb_controller.py --help
```

## Configuration

There is currently no configuration file or environment-variable settings.
Behaviour is controlled purely by CLI flags (`--execute`, `--tap`, `--swipe`,
`--swipe-duration`, `--text`, `--key`, `--serial`, `--timeout`, `--width`,
`--height`, `--output`, `--info`, `--hierarchy`, `--ocr`, `--json`,
`--min-ocr-confidence`, `--compare`, `--compare-threshold`,
`--change-threshold`) and by defaults in the source:

- display size detected via `wm size` on `--execute` (fallback `--width/--height`, else 1080×2400)
- default swipe duration 300 ms (0–60000 ms); ADB timeout 10 s (`--timeout`)
- screenshots directory `screenshots/` (next to the project root)

Configuration management is planned for Phase 5 — see [Roadmap](ROADMAP.md).

## Agent loop (Phase 3 — mock planner, no AI yet)

```zsh
# Dry-run: show what would happen; no device is contacted
uv run python src/agent/cli.py "go home" --no-log
uv run python src/agent/cli.py "type hello" --no-log
uv run python src/agent/cli.py "Open Settings" --no-log   # rejected as ambiguous (mock planner)
# Execute (asks for approval first; sensitive/uncertain actions re-confirmed)
uv run python src/agent/cli.py "go home" --execute --serial <serial> --max-actions 5
```

Supported actions: `tap`, `swipe`, `type_text`, `press_key` (`BACK`/`HOME`/`ENTER`/`APP_SWITCH`), `wait` — each validated against the detected display. Dry-run is the default; execution requires `--execute` plus interactive approval. The deterministic mock planner understands only the tiny grammar in `--help`; everything else is rejected as ambiguous. No AI/NLU is implemented yet (Phase 4). Session logs (`logs/agent.jsonl`, git-ignored) record action types/statuses only — never typed text, screenshots, hierarchy XML, or OCR text.

## Troubleshooting

| Symptom | Likely cause / fix |
| --- | --- |
| `adb: command not found` | Install platform-tools and make sure `adb` is on your `PATH`; verify with `adb --version` |
| `adb devices` shows `unauthorized` | Unlock the phone and accept the *Allow USB debugging?* prompt |
| `adb devices` is empty | Try another USB cable/port, enable USB debugging, or run `adb kill-server && adb start-server` |
| `ADB did not return a valid PNG image` | The device/emulator did not return PNG data — check `adb devices` state and retry |
| `ValueError: Invalid X/Y coordinate` | Coordinates exceed the detected display; in dry-run use `--width/--height` matching your device |
| `AdbError: ... timed out` / `failed (exit N)` on `--execute` | ADB timed out or failed (message shows command + stderr); re-run in dry-run mode to inspect it. Actions are never auto-retried |
| `tesseract` not found (OCR) | Install Tesseract (`sudo apt install tesseract-ocr` on Debian/Ubuntu), or run without `--ocr`. OCR works offline on saved images |
| `HierarchyError: Malformed UI hierarchy XML` | `uiautomator dump` output was unreadable (e.g. screen locked / dump interrupted); retry, or capture without `--hierarchy` |

## Known limitations

- `input text` limitations: newlines cannot be typed (use `--key ENTER`);
  quotes/backslashes and some IME-specific characters may still be
  device/keyboard dependent. Spaces (`%s`) and `%` (`%%`) are escaped; shell
  metacharacters are backslash-escaped, but exotic Unicode/combining input is
  not guaranteed on every IME.
- Only `BACK`, `HOME`, `ENTER`, and `APP_SWITCH` key events are allowed.
- In dry-run mode the display falls back to 1080×2400 unless `--width/--height`
  are given (no device is contacted in dry-run).
- Screenshot comparison reports visual change only; it cannot prove an
  action succeeded. OCR requires the optional Tesseract system executable.
- The agent planner is a deterministic mock (tiny grammar: `go home`, `go back`, `press enter`, `recent apps`, `type <text>`, `tap <visible label>`, `swipe up/down/left/right`, `wait <n>s`); ambiguous tasks are rejected. Real understanding is Phase 4.
- Verification distinguishes SUCCESS/FAILURE/UNCERTAIN; a changed screenshot alone never proves success, and uncertain results stop the session. Actions are deliberately never retried.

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
