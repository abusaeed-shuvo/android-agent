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

- ❌ OCR integration
- ❌ UI element identification (hierarchy/other signals)
- ❌ Human- and model-readable screen descriptions
- ❌ Coordinate mapping and validation against the *detected* display size
- ❌ Screenshot-based verification that an action had the intended effect

## Phase 3 — Agent functionality

Goal: turn a natural-language instruction into verified device actions.

- ❌ Natural-language task interpretation
- ❌ Observation → planning → action → verification loop
- ❌ Multi-step task execution
- ❌ Safe action policies (allow-lists, confirmations, dry-run by default)
- ❌ Recovery from failed or unexpected actions

## Phase 4 — AI integration

Goal: optional intelligence that still runs on modest hardware.

- ❌ Lightweight local vision-language models
- ❌ Model/runtime abstraction so providers can be swapped
- ❌ Optional external model providers
- ❌ Resource-aware inference suitable for low-memory systems

Note: `numpy`, `opencv-python`, `pillow`, and `pydantic` are already declared in
`pyproject.toml` in preparation for this and Phase 2 work, but are not used by
the current code.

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
