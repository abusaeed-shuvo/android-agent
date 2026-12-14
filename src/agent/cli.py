#!/usr/bin/env python3
"""Agent CLI: propose (dry-run) or, with --execute + approval, run a task.

Without ``--execute`` nothing touches the phone: a synthetic 1080x2400
observation is used and the deterministic mock planner may reject the task
as ambiguous. With ``--execute`` the device is observed, the plan shown,
and approval required before the first action (again for sensitive/uncertain
). Never run without asking the user on a real device.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.agent import AndroidAgent
from agent.executor import Executor
from agent.llm_planner import DEFAULT_ENDPOINT, LlmPlanner, LlmPlannerError
from agent.models import (
    DEFAULT_MAX_ACTIONS,
    DEFAULT_MAX_STEPS,
    describe_action,
    sensitivity_of,
)
from agent.planner import DeterministicMockPlanner
from agent.verifier import Verifier
from control.adb_controller import ADBController, Device
from device.adb import DEFAULT_TIMEOUT_SECONDS, AdbError
from vision.approval import interactive_review
from vision.models import DeviceSummary, ScreenObservation, is_sensitive_text
from vision.screen_observer import observe_screen
from vision.vision_provider import OpenAIVisionProvider, VisionProviderError


def build_parser():
    p = argparse.ArgumentParser(
        description="Android agent (dry-run by default; deterministic mock planner, no AI yet)"
    )
    p.add_argument(
        "task",
        help="task, e.g. 'Open Settings' (mock planner supports only: go home/back, press enter, recent apps, type <text>, tap <visible label>, swipe up/down/left/right, wait <n>s)",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="actually execute (requires interactive approval); default is dry-run",
    )
    p.add_argument("--serial", help="ADB device serial")
    p.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="ADB timeout"
    )
    p.add_argument("--max-actions", type=int, default=DEFAULT_MAX_ACTIONS)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    p.add_argument("--width", type=int, default=1080, help="dry-run display width")
    p.add_argument("--height", type=int, default=2400, help="dry-run display height")
    p.add_argument(
        "--log",
        default=str(Path(__file__).resolve().parents[2] / "logs" / "agent.jsonl"),
        help="session log path (redacted)",
    )
    p.add_argument("--no-log", action="store_true", help="disable session logging")
    p.add_argument(
        "--planner",
        choices=["mock", "local"],
        default="mock",
        help="planner: deterministic mock (default, offline) or local LLM",
    )
    p.add_argument(
        "--llm-endpoint",
        default=DEFAULT_ENDPOINT,
        help="local model server base URL (loopback only by default; llama.cpp :8080)",
    )
    p.add_argument(
        "--llm-model", default="local-model", help="model id sent to the server"
    )
    p.add_argument(
        "--llm-timeout",
        type=float,
        default=120.0,
        help="local inference timeout seconds (CPU models can be slow)",
    )
    p.add_argument(
        "--llm-allow-nonlocal",
        action="store_true",
        help="allow a non-loopback endpoint (NOT recommended: screen data leaves this machine)",
    )
    p.add_argument(
        "--llm-json-schema",
        action="store_true",
        help="request llama.cpp json_schema constrained decoding (server must support it)",
    )
    p.add_argument(
        "--llm-debug",
        action="store_true",
        help="print a structure-only summary (keys/lengths/types, never values) of the model output to stderr on failure",
    )
    p.add_argument(
        "--llm-observation-max-elements",
        type=int,
        default=40,
        help="max elements in the compact observation sent to the local model",
    )
    p.add_argument(
        "--visual",
        action="store_true",
        help="Phase 5: also OCR the screenshot into visual candidates "
        "(unverified; never tapped automatically). Combine with --execute to observe",
    )
    p.add_argument(
        "--ocr",
        action="store_true",
        default=None,
        help="run Tesseract OCR (implies visual extraction when --visual is set)",
    )
    p.add_argument(
        "--no-ocr",
        action="store_false",
        dest="ocr",
        help="disable OCR even if --visual/--ocr given",
    )
    p.add_argument(
        "--min-ocr-confidence",
        type=float,
        default=0.0,
        help="minimum OCR confidence 0..1 (default: 0.0)",
    )
    p.add_argument(
        "--max-ocr-results",
        type=int,
        default=None,
        help="cap OCR/visual results (default: visual cap 50)",
    )
    p.add_argument(
        "--show-visual",
        action="store_true",
        help="print OCR text/bounds + unverified candidates in dry-run output "
        "(secret-filtered; requires a visual observation)",
    )
    p.add_argument(
        "--llm-observation-max-chars",
        type=int,
        default=6000,
        help="max characters in the compact observation sent to the local model",
    )
    # Phase 6: optional multimodal vision (untrusted candidates only).
    p.add_argument(
        "--vision",
        action="store_true",
        help="enable optional vision-model analysis of the screenshot (unverified candidates; never auto-tapped)",
    )
    p.add_argument(
        "--vision-endpoint",
        default="http://127.0.0.1:1234",
        help="OpenAI-compatible vision base URL (loopback/private only by default)",
    )
    p.add_argument(
        "--vision-model",
        default="local-model",
        help="vision model id sent to the endpoint",
    )
    p.add_argument(
        "--vision-timeout",
        type=float,
        default=120.0,
        help="vision request timeout seconds",
    )
    p.add_argument(
        "--vision-allow-nonlocal",
        action="store_true",
        help="allow non-local vision endpoint (NOT recommended: screenshots leave this machine)",
    )
    p.add_argument(
        "--vision-max-tokens",
        type=int,
        default=1024,
        help="max tokens for vision reply",
    )
    p.add_argument(
        "--review-vision",
        action="store_true",
        help="dry-run: interactively review a vision candidate for a one-time approval record (no device action)",
    )
    return p


def _ask(prompt):
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


# Same redaction pattern as AgentSession.log_record(): "type <payload>" tasks
# must never echo the payload that would be typed.
_TASK_TYPE_RE = re.compile(r"(?i)^type\s+.+")


def _redact_task(task: str) -> str:
    return _TASK_TYPE_RE.sub("type <redacted>", task.strip())


def _swipe_direction(action) -> str:
    """Cardinal direction from the dominant axis; never guess diagonals."""
    if None in (action.x1, action.y1, action.x2, action.y2):
        return "unknown"
    dx = action.x2 - action.x1
    dy = action.y2 - action.y1
    if dx == 0 and dy == 0:
        return "none"
    if abs(dx) != abs(dy):
        if abs(dy) > abs(dx):
            return "up" if dy < 0 else "down"
        return "left" if dx < 0 else "right"
    return "custom"


def format_action_details(action, index: int) -> str:
    """One dry-run line for a validated action.

    Shows type and relevant non-sensitive parameters only: typed text is
    reduced to its length, ``description``/free-text fields are never shown,
    and the confirmation flag mirrors the sensitive/uncertain check that
    gates execution (see ``AndroidAgent.run``).
    """
    sens = sensitivity_of(action)
    confirmation = "required" if sens in ("sensitive", "uncertain") else "not_required"
    if action.type == "tap":
        details = f"x={action.x} y={action.y}"
        if action.label:
            details += f" label={action.label!r}"
    elif action.type == "swipe":
        details = (
            f"({action.x1},{action.y1})->({action.x2},{action.y2}) "
            f"direction={_swipe_direction(action)} duration_ms={action.duration_ms}"
        )
    elif action.type == "type_text":
        details = f"text_length={len(action.text or '')} chars (redacted)"
    elif action.type == "press_key":
        details = f"key={(action.key or '').upper()}"
    elif action.type == "wait":
        details = f"seconds={action.seconds}"
    else:  # pragma: no cover - ActionType is a closed Literal
        details = describe_action(action)
    return (
        f"  {index}. {action.type} {details} "
        f"sensitivity={sens} confirmation={confirmation}"
    )


def format_plan_details(plan) -> list[str]:
    """Dry-run lines for a whole plan (no reasoning/expected free text)."""
    status = getattr(plan, "status", "action_available")
    if status != "action_available":
        note = {
            "task_completed": "task appears already completed; no action planned",
            "more_information_required": "more information required; no action planned",
            "task_impossible": (
                "cannot be completed with the current observation or "
                "available capabilities (not necessarily permanently impossible); "
                "no action planned"
            ),
        }.get(status, "no action planned")
        return [
            f"Planned actions (dry-run): {status} -- {note}",
            "  Plan requires_confirmation: false",
        ]
    lines = [
        "Planned actions (dry-run, validated):",
        f"  Plan requires_confirmation: {str(plan.needs_confirmation).lower()}",
    ]
    lines.extend(
        format_action_details(action, i)
        for i, action in enumerate(plan.actions, start=1)
    )
    return lines


class _CapturingPlanner:
    """Dry-run-only delegate that remembers the last plan for display.

    Planning behavior is unchanged: ``plan`` is forwarded exactly once and
    its result (or exception) propagates untouched. Used only when not
    executing, so approval/execution safeguards are unaffected.
    """

    def __init__(self, planner):
        self._planner = planner
        self.last_plan = None
        self.last_observation = None

    def __getattr__(self, name):
        return getattr(self._planner, name)

    def plan(self, task, observation, *, previous=None, step=0):
        # Capture before delegating so dry-run diagnostics (e.g. --show-visual)
        # still have the observation when the planner rejects the task.
        self.last_observation = observation
        plan = self._planner.plan(task, observation, previous=previous, step=step)
        self.last_plan = plan
        return plan


def _make_vision_provider(args):
    if not getattr(args, "vision", False):
        return None
    try:
        return OpenAIVisionProvider(
            args.vision_endpoint,
            args.vision_model,
            timeout=args.vision_timeout,
            allow_nonlocal=args.vision_allow_nonlocal,
            max_tokens=args.vision_max_tokens,
        )
    except VisionProviderError as exc:
        print(f"Error: vision config: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def main(argv=None):
    args = build_parser().parse_args(argv)
    vision_provider = _make_vision_provider(args)
    if getattr(args, "review_vision", False) and args.execute:
        print(
            "Error: --review-vision is dry-run only (no device action)", file=sys.stderr
        )
        raise SystemExit(2)
    if not (0.0 <= args.min_ocr_confidence <= 1.0):
        print("Error: --min-ocr-confidence must be 0..1", file=sys.stderr)
        raise SystemExit(2)
    planner = DeterministicMockPlanner()
    llm = None
    if args.planner == "local":
        try:
            llm = LlmPlanner(
                args.llm_endpoint,
                args.llm_model,
                timeout=args.llm_timeout,
                max_actions=args.max_actions,
                allow_nonlocal=args.llm_allow_nonlocal,
                use_json_schema=args.llm_json_schema,
                debug=args.llm_debug,
                observation_max_elements=args.llm_observation_max_elements,
                observation_max_chars=args.llm_observation_max_chars,
            )
        except LlmPlannerError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        planner = llm
        ok, detail = llm.health_check()
        print(
            f"Local model server ({args.llm_endpoint}): {'available' if ok else 'UNAVAILABLE'} ({detail})"
        )
        if not ok:
            print(
                "Start a local server first, e.g. llama-server -m MODEL.gguf "
                "--host 127.0.0.1 --port 8080 -c 4096 (see README), or use "
                "--planner mock. No external fallback is attempted.",
                file=sys.stderr,
            )
    if args.execute:
        controller = ADBController(
            dry_run=False, serial=args.serial, timeout=args.timeout
        )
        try:
            controller.ensure_ready()
        except (AdbError, TypeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        client = controller.client

        def observer():
            return observe_screen(
                client=client,
                hierarchy=True,
                ocr=bool(args.ocr),
                visual=args.visual or vision_provider is not None,
                min_ocr_confidence=args.min_ocr_confidence,
                max_ocr_results=args.max_ocr_results,
                vision_provider=vision_provider,
                vision_task_hint=args.task,
            )

        def approver(plan, is_sensitive):
            kind = (
                "sensitive/uncertain action confirmation"
                if is_sensitive
                else "plan approval"
            )
            print(f"\n{kind.upper()}: {plan.reasoning}")
            for a in plan.actions:
                print(f"  - {describe_action(a)}")
            print(f"expected: {plan.expected_outcome}")
            return _ask("Approve? [y/N] ")
    else:
        controller = ADBController(
            dry_run=True,
            device=Device(width=args.width, height=args.height),
            serial=args.serial,
            timeout=args.timeout,
        )

        def observer():
            # Observation-only live capture when visual/OCR was explicitly
            # requested: screenshots + OCR, never execution (controller stays
            # dry_run). Otherwise keep the synthetic offline observation.
            if args.visual or args.ocr or vision_provider is not None:
                return observe_screen(
                    client=ADBController(
                        dry_run=True, serial=args.serial, timeout=args.timeout
                    ).client,
                    hierarchy=True,
                    ocr=bool(args.ocr),
                    visual=args.visual or vision_provider is not None,
                    min_ocr_confidence=args.min_ocr_confidence,
                    max_ocr_results=args.max_ocr_results,
                    vision_provider=vision_provider,
                    vision_task_hint=args.task,
                    quiet=True,
                )
            return ScreenObservation.now(
                device=DeviceSummary(width=args.width, height=args.height)
            )

        approver = None
    agent_planner = planner
    capturing_planner = None
    if not args.execute:
        capturing_planner = _CapturingPlanner(planner)
        agent_planner = capturing_planner
    agent = AndroidAgent(
        agent_planner,
        Executor(controller),
        Verifier(),
        observer=observer,
        approver=approver,
        execute=args.execute,
        max_steps=args.max_steps,
        max_actions=args.max_actions,
        log_path=None if args.no_log else args.log,
    )
    session = agent.run(args.task)
    print(f"Task: {_redact_task(args.task)}")
    print(f"Mode: {'execute' if args.execute else 'dry-run (no device action)'}")
    if llm is not None:
        valid = {True: "valid", False: "INVALID", None: "not attempted"}[
            llm.last_response_valid
        ]
        print(
            f"Planner: {llm.name} (local LLM at {args.llm_endpoint}, model {args.llm_model!r}); "
            f"response: {valid}; plan passed validation: {llm.last_response_valid is True}"
        )
    else:
        print(f"Planner: {planner.name} (deterministic mock -- no AI)")
    print(
        f"Status: {session.status}  steps={session.steps}  actions={session.planned_action_types}"
    )
    if (
        not args.execute
        and capturing_planner is not None
        and capturing_planner.last_plan is not None
    ):
        for line in format_plan_details(capturing_planner.last_plan):
            print(line)
    for r in session.results:
        print(
            f"  action: {r.action_type} -> {r.status}"
            + (f" ({r.error})" if r.error else "")
        )
    for v in session.verifications:
        print(f"  verification: {v.status} -- {v.reason}")
    if (
        getattr(args, "show_visual", False)
        and capturing_planner is not None
        and capturing_planner.last_observation is not None
    ):
        for line in format_visual_summary(capturing_planner.last_observation):
            print(line)
    if (
        getattr(args, "review_vision", False)
        and not args.execute
        and capturing_planner is not None
        and capturing_planner.last_observation is not None
    ):
        approval = maybe_review_vision(
            capturing_planner.last_observation, serial=args.serial or "unknown"
        )
        if approval is not None:
            print(
                f"Vision approval recorded (dry-run, NOT executed): candidate={approval.candidate_id} action={approval.action_type} centre=({approval.center_x},{approval.center_y}) expires_in<=120s one-time only"
            )
        else:
            print("Vision review: no approval granted.")
    for e in session.errors:
        print(f"  error: {e}", file=sys.stderr)
    if not args.execute:
        print("Dry-run only. Re-run with --execute to act (approval required).")
    raise SystemExit(
        0
        if str(session.status)
        in ("dry_run", "completed", "SessionStatus.DRY_RUN", "SessionStatus.COMPLETED")
        or session.status.value in ("dry_run", "completed")
        else 1
    )


def format_visual_summary(observation, *, max_items: int = 20) -> list[str]:
    """Dry-run visual section: verified vs OCR vs unverified, secret-filtered.

    Never prints sensitive OCR content. OCR texts and unverified candidates
    are shown separately from verified hierarchy targets.
    """
    visual = getattr(observation, "visual", None)
    lines: list[str] = []
    verified = [
        e
        for e in (observation.elements or [])
        if e.source == "hierarchy" and e.bounds is not None
    ]
    lines.append(f"Verified hierarchy targets: {len(verified)}")
    if visual is None:
        lines.append("Visual observation: not requested")
        return lines
    lines.append(f"Visual observation status: {visual.status}")
    if visual.status == "unavailable":
        lines.append(
            "OCR capability: missing/unavailable (Tesseract not installed or failed)"
        )
    ocr_texts = [x for x in visual.texts if not is_sensitive_text(x.text)][:max_items]
    unverified = [
        c for c in visual.unverified_candidates if not is_sensitive_text(c.label)
    ][:max_items]
    if ocr_texts:
        lines.append(f"OCR-detected text ({len(ocr_texts)} shown):")
        for x in ocr_texts:
            b = x.bounds
            where = f" bounds=[{b.left},{b.top},{b.right},{b.bottom}]" if b else ""
            lines.append(f"  - {x.text!r}{where} confidence={x.confidence:.2f}")
    if unverified:
        lines.append(
            f"Unverified visual candidates (not tappable, {len(unverified)} shown):"
        )
        for c in unverified:
            b = c.bounds
            where = f" bounds=[{b.left},{b.top},{b.right},{b.bottom}]" if b else ""
            lines.append(f"  - {c.label!r}{where} source={c.source}")
    for lim in visual.limitations:
        lines.append(f"  limitation: {lim}")
    # Phase 6 vision section (secret-filtered, unverified)
    if getattr(visual, "vision_status", None) is not None:
        lines.append(f"Vision status: {visual.vision_status}")
        if visual.screen_description and not is_sensitive_text(
            visual.screen_description
        ):
            lines.append(
                f"Vision description (untrusted): {visual.screen_description[:300]}"
            )
        for t in [x for x in visual.visible_text if not is_sensitive_text(x)][
            :max_items
        ]:
            lines.append(f"  vision text: {t!r}")
        if visual.target_visible is not None:
            lines.append(f"Vision target_visible: {visual.target_visible}")
        if visual.ambiguous:
            lines.append("Vision ambiguous: true (no candidates accepted)")
        for u in visual.uncertainties[:5]:
            if not is_sensitive_text(u):
                lines.append(f"  vision uncertainty: {u}")
        vcands = [
            c
            for c in visual.candidates
            if c.source == "future_vision_model" and not is_sensitive_text(c.label)
        ][:max_items]
        if vcands:
            lines.append(
                f"Vision-model candidates (unverified, not tappable without one-time approval, {len(vcands)} shown):"
            )
            for c in vcands:
                b = c.bounds
                where = (
                    f" bounds=[{b.left},{b.top},{b.right},{b.bottom}] centre=({b.center_x},{b.center_y})"
                    if b
                    else ""
                )
                lines.append(
                    f"  - {c.label!r}{where} type={c.candidate_type} confidence={c.confidence} verified_clickable=false"
                )
    return lines


def maybe_review_vision(observation, *, serial="unknown") -> object | None:
    """Dry-run interactive review; returns approval record or None (no action)."""
    visual = getattr(observation, "visual", None)
    if visual is None or getattr(visual, "vision_status", None) is None:
        return None
    cands = [c for c in visual.candidates if c.source == "future_vision_model"]
    if not cands:
        print("No vision-model candidates to review.")
        return None
    from agent.llm_planner import derive_foreground_package

    w = (observation.device.width if observation.device else None) or visual.width or 0
    h = (
        (observation.device.height if observation.device else None)
        or visual.height
        or 0
    )
    shot = observation.screenshot.path if observation.screenshot else ""
    return interactive_review(
        cands,
        action_type="tap",
        device_serial=serial or "unknown",
        width=w,
        height=h,
        foreground_package=derive_foreground_package(observation),
        screenshot_path=shot,
        screenshot_sha256_value=visual.screenshot_sha256 or "unknown",
    )


if __name__ == "__main__":
    main()
