# Roadmap

This roadmap describes the intended direction of `android-agent`. The phases are
**proposals, not promises or deadlines** — items may be reordered, changed, or
dropped based on testing and feedback.

Status markers:

- ✅ Done — implemented and usable today
- ⚠️ Partial — started, but incomplete
- ❌ Planned — not started

## Phase 1 — Core foundation

Goal: talk to a real Android device reliably and safely over ADB.

- ✅ Reliable ADB connection via shared `AdbClient` (`src/device/adb.py`): subprocess
  calls (`adb exec-out`, `adb shell`), optional `--serial`, configurable `--timeout`
- ✅ Device information (model, Android version, display size) via `getprop`/`wm size`
  in a reusable `DeviceInfo` structure
- ✅ Display resolution detection — `wm size` (override preferred), malformed output
  handled; `--width/--height` fallback for dry-run
- ✅ Screenshot capture (`adb exec-out screencap -p`, PNG validation, timeouts)
- ✅ Tap, swipe (validated duration), text (`--text` CLI flag, `%s`/`%%` escaping),
  and key-event controls (`BACK`, `HOME`, `ENTER`, `APP_SWITCH`)
- ✅ Coordinate bounds validation before any action
- ✅ Dry-run execution (default); real actions require `--execute` and pass
  ADB/device/display readiness checks first; actions are never silently retried
- ✅ Error handling — `AdbError` with command/exit/stderr, timeouts, clean CLI errors
- ✅ Test suite — `uv run pytest` (mocked ADB, no device required)
- ⚠️ Action logging — printed to stdout; no log files or structured logging yet

## Phase 2 — Screen understanding

Goal: know what is on the screen, not just capture it.

- ✅ OCR integration — optional Tesseract executable via subprocess
  (`src/vision/ocr.py`); clear install error when unavailable; works offline
  on saved screenshots; confidence filtering
- ✅ UI element identification — `uiautomator dump` hierarchy parsed into
  `UiElement`s (`src/vision/hierarchy.py`)
- ✅ Human- and model-readable screen descriptions — unified
  `ScreenObservation` JSON (`src/vision/models.py`,
  `screen_observer.py --hierarchy/--ocr/--json`), hierarchy/OCR de-duplicated
  with `source` preserved
- ✅ Coordinate mapping and validation against the *detected* display size —
  `bounds_center`, `validate_coordinates`, `is_within_display`,
  `tap_coordinates` (observation only; nothing taps)
- ✅ Screenshot comparison — OpenCV diff of two saved screenshots
  (`src/vision/comparison.py`, `--compare BEFORE AFTER`); reports visual
  change only and does **not** prove an action succeeded
- ⚠️ Screenshot-based verification that an action had the intended effect —
  visual-change detection exists; no action-result verification yet

## Phase 3 — Agent functionality

Goal: turn a natural-language instruction into verified device actions.

- ⚠️ Natural-language task interpretation — deterministic mock planner (default) plus optional local-LLM planner (`--planner local`, text-only, strictly validated; live inference untested)
- ✅ Observation → planning → action → verification loop — bounded, single-pass unless planner returns `is_complete=False` (`src/agent/`)
- ⚠️ Multi-step task execution — loop supports it via `is_complete=False` plans; mock planner only emits single-step plans
- ✅ Safe action policies (allow-lists, confirmations, dry-run by default) — `--execute` + approval; sensitive/uncertain actions re-confirmed; no retries
- ⚠️ Recovery from failed or unexpected actions — stops safely on failure/uncertainty and reports; no automatic recovery/retry by design

## Phase 4 — AI integration

Goal: optional intelligence that still runs on modest hardware.

- ❌ Lightweight local vision-language models — text-only planning implemented; no screenshots/vision yet
- ✅ Model/runtime abstraction so providers can be swapped — `Planner` protocol (`mock` | `local`); local LLM behind an OpenAI-compatible endpoint
- ❌ Optional external model providers — deliberately not implemented; no cloud fallback
- ⚠️ Resource-aware inference suitable for low-memory systems — small GGUF guidance documented (0.6B/1.7B Q4_K_M, ctx 4096); live inference quality untested

Note: `numpy`, `opencv-python`, `pillow`, and `pydantic` are declared in
`pyproject.toml` and now used by the Phase 2 vision code; OCR additionally
uses the optional system `tesseract` executable (no new Python deps).

## Phase 5 — Usability

Goal: make the tool pleasant to run, debug, and contribute to.

- ❌ Interactive CLI
- ❌ Configuration management (file/env settings instead of hardcoded defaults)
- ❌ Better logging and debugging (log files, verbosity levels, action traces)
- ⚠️ Documentation and examples — README/ROADMAP/CONTRIBUTING exist; worked
  examples are still TODO
- ✅ Test suite — `tests/` (mocked subprocess; see Phase 1)

## How to influence the roadmap

Open an issue describing the use case (see [CONTRIBUTING.md](CONTRIBUTING.md)).
Priorities will favour reliability, safety (dry-run first), and keeping the
project small enough to run locally.
