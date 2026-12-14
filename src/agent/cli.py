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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.agent import AndroidAgent
from agent.executor import Executor
from agent.llm_planner import DEFAULT_ENDPOINT, LlmPlanner, LlmPlannerError
from agent.models import DEFAULT_MAX_ACTIONS, DEFAULT_MAX_STEPS, describe_action
from agent.planner import DeterministicMockPlanner
from agent.verifier import Verifier
from control.adb_controller import ADBController, Device
from device.adb import DEFAULT_TIMEOUT_SECONDS, AdbError
from vision.models import DeviceSummary, ScreenObservation
from vision.screen_observer import observe_screen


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
    return p


def _ask(prompt):
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main(argv=None):
    args = build_parser().parse_args(argv)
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
            return observe_screen(client=client, hierarchy=True)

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
            return ScreenObservation.now(
                device=DeviceSummary(width=args.width, height=args.height)
            )

        approver = None
    agent = AndroidAgent(
        planner,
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
    print(f"Task: {args.task}")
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
    for r in session.results:
        print(
            f"  action: {r.action_type} -> {r.status}"
            + (f" ({r.error})" if r.error else "")
        )
    for v in session.verifications:
        print(f"  verification: {v.status} -- {v.reason}")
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


if __name__ == "__main__":
    main()
