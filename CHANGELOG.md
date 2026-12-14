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

- Phase 2 screen understanding (observation only — no new device actions):
  - `src/vision/models.py`: Pydantic `Bounds`, `UiElement`, `OcrElement`,
    `ScreenshotInfo`, `DeviceSummary`, `ScreenObservation` (safe JSON
    serialization), plus `bounds_center`, `validate_coordinates`,
    `is_within_display`, `tap_coordinates`, hierarchy/OCR de-duplication
    with `source` preserved.
  - `src/vision/hierarchy.py`: `uiautomator dump` extraction via the shared
    ADB client (new `AdbClient.pull()` in `src/device/adb.py`); stdlib XML
    parsing into elements with text/content-desc/resource-id/class/package,
    clickable/scrollable/focused/enabled and bounds validated against the
    display; unique remote temp path, local temp file, cleanup in `finally`.
  - `src/vision/ocr.py`: optional Tesseract OCR via subprocess (argument
    list, timeout, TSV parsing, confidence filtering, bounds/center
    conversion); clear Linux install hint when `tesseract` is missing;
    works offline on saved screenshots.
  - `src/vision/comparison.py`: OpenCV comparison of two saved screenshots —
    changed flag, changed-pixel percentage, mean absolute difference,
    dimensions; configurable noise/change thresholds; dimension mismatches
    reported instead of silently resized.
  - `screen_observer.py` CLI: `--hierarchy`, `--ocr`, `--json`,
    `--min-ocr-confidence`, `--compare BEFORE AFTER` (fully offline),
    `--compare-threshold`, `--change-threshold`. In `--json` mode stdout is
    pure JSON (progress goes to stderr). Existing `--output`/`--info`/
    `--serial`/`--timeout` behavior and `capture_screen()`/`get_device_info()`
    APIs are unchanged.
  - Tests: `tests/test_hierarchy.py`, `tests/test_comparison.py`,
    `tests/test_ocr.py`, `tests/test_models.py`, plus Phase 2 CLI tests in
    `tests/test_screen_observer.py` (all mocked; no device required).

- Phase 3 agent loop (model-independent orchestration, no AI yet):
  - `src/agent/models.py`: Pydantic allow-list actions (tap/swipe/type_text/press_key/wait), Plan, ActionResult, VerificationResult, AgentSession; coordinate/key/duration/text-length/wait/max-actions validation; tri-state sensitivity; typed text redacted from descriptions/logs.
  - `src/agent/planner.py`: `Planner` protocol + `DeterministicMockPlanner` (tiny explicit grammar; ambiguous tasks rejected). Phase 4 LLM planner plugs in here.
  - `src/agent/executor.py`: maps validated actions to existing `ADBController`; dry-run preserved; stop-on-first-failure, no retries, cancellation between actions.
  - `src/agent/verifier.py`: re-observe + conditions (expected_text/expected_element/screen_changed/screen_unchanged) -> SUCCESS/FAILURE/UNCERTAIN; a changed screenshot alone never proves success.
  - `src/agent/agent.py` + `cli.py`: bounded observe->plan->validate->approve->act->verify loop; `--execute` + interactive approval, separate confirmation for sensitive/uncertain actions; redacted JSONL session log in `logs/` (git-ignored). Invocation: `uv run python src/agent/cli.py "go home"` (dry-run by default). Tests: `tests/test_agent_models.py`, `test_agent_executor.py`, `test_agent_verifier_loop.py` (all mocked, no device).

- Phase 4 local LLM planner (optional; mock planner remains default):
  - `src/agent/llm_planner.py`: `LlmPlanner` implementing the `Planner` protocol over a local OpenAI-compatible server (llama.cpp/LM Studio/Ollama), stdlib `urllib` transport (zero new deps), loopback-only by default, configurable endpoint/model/timeout/context guidance, one bounded request (no retry, never any cloud fallback), optional `json_schema` constrained decoding.
  - Compact secret-scrubbed observation (≤40 elements/6000 chars, clickable/enabled/bounds/centers, capped OCR; no screenshots/XML); strict JSON parsing (fences rejected, one closed `</think>` tolerated) → intermediate Pydantic model → existing `AgentAction`/`Plan` + `validate_plan` (allow-list, coords, keys, text/wait limits, `max_actions`).
  - Safety: model-supplied `sensitive`/`requires_confirmation`/permission fields stripped; sensitivity recomputed by trusted code (labelled benign taps cleared like the mock planner; `type_text`/`ENTER`/unlabelled taps stay uncertain); system prompt treats screen text as untrusted data and forbids inventing elements or bypassing auth dialogs. Existing dry-run/approval flow unchanged.
  - CLI: `--planner mock|local`, `--llm-endpoint/-model/-timeout/-allow-nonlocal/-json-schema`; health probe (`GET /v1/models`) and response-validity reporting. **Not live-tested** (no model server/GGUF on this machine; tests mock the transport — 32 new tests in `tests/test_agent_llm_planner.py`, full suite 172 passed).

### Known limitations of the unreleased code

- Display size now detected from the device; dry-run falls back to 1080×2400
  unless `--width/--height` are given. Phase 2 adds observation-only screen
  understanding (hierarchy, optional Tesseract OCR, screenshot comparison,
  unified JSON); deterministic mock planner only (no AI/NLU yet), and a changed screenshot does not
  prove an action succeeded.
