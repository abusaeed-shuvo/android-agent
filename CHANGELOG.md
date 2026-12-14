# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Note: the version `0.1.0` declared in `pyproject.toml` has not been tagged or
released yet. Everything below is unreleased work in progress.

## [Unreleased]

### Added

- Phase 1 core foundation: shared `AdbClient` (`src/device/adb.py`) with
  `--serial` support, configurable timeouts, dynamic display detection
  (`wm size`), `DeviceInfo`, and no-retry `AdbError` handling; controller
  `--text`/`--width`/`--height`/`--serial`/`--timeout` flags, swipe-duration
  and text (`%s`/`%%`) validation; pytest suite (mocked ADB).
- ADB controller (`src/control/adb_controller.py`): tap, swipe, text (`text()`
  method, no CLI flag yet), and allow-listed key events (`BACK`, `HOME`,
  `ENTER`, `APP_SWITCH`) via `adb shell input`, with coordinate validation and
  a dry-run-by-default safety switch (`--execute` to run for real).
- Screen observer (`src/vision/screen_observer.py`): screenshot capture via
  `adb exec-out screencap -p` with PNG validation and timestamped output in
  `screenshots/`, plus device model/Android-version reporting via `getprop`.
- Project scaffolding: `pyproject.toml` + `uv.lock` (Python 3.13+; runtime
  `numpy`, `opencv-python`, `pillow`, `pydantic` declared for planned vision
  work; dev tools `pytest` and `ruff`), and `.python-version`.
- GitHub preparation: `README.md`, `ROADMAP.md`, `CONTRIBUTING.md`,
  `SECURITY.md`, `CODE_OF_CONDUCT.md`, MIT `LICENSE`, `.gitignore`,
  `.editorconfig`, `.gitattributes`, issue/PR templates, and a CI workflow
  (ruff + dry-run smoke check).
- Empty placeholder directories `src/agent/`, `screenshots/`, and `logs/`
  (with `.gitkeep`) for the planned agent loop, captures, and logs.

### Known limitations of the unreleased code

- Display size now detected from the device; dry-run falls back to 1080×2400
  unless `--width/--height` are given. No OCR/screen understanding/AI yet.
