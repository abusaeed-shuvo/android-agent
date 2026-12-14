#!/usr/bin/env python3
"""Bounded observe -> plan -> validate -> approve -> act -> verify loop.

Single-pass by default: one plan per run unless the planner returns a plan
with ``is_complete=False`` (multi-step). The deterministic mock planner only
returns complete single-step plans, so the loop always terminates in one
pass -- no retry loops. Dry-run never observes a device or acts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from agent.executor import Executor
from agent.models import (
    DEFAULT_MAX_ACTIONS,
    DEFAULT_MAX_STEPS,
    AgentSession,
    Plan,
    SessionStatus,
    describe_action,
    sensitivity_of,
    validate_plan,
)
from agent.planner import AmbiguousTaskError, Planner
from agent.verifier import Verifier
from device.adb import AdbError
from vision.comparison import ComparisonError, compare_images
from vision.models import ScreenObservation
from vision.screen_observer import observe_screen

Observer = Callable[[], ScreenObservation]
Approver = Callable[[Plan, bool], bool]  # (plan, is_sensitive_confirmation) -> approved


def _dims(obs):
    d = obs.device
    return (d.width or 1080, d.height or 2400) if d else (1080, 2400)


class AndroidAgent:
    def __init__(
        self,
        planner: Planner,
        executor: Executor,
        verifier: Verifier | None = None,
        *,
        observer: Observer | None = None,
        approver: Approver | None = None,
        execute: bool = False,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_actions: int = DEFAULT_MAX_ACTIONS,
        log_path: str | Path | None = None,
    ):
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if max_actions <= 0:
            raise ValueError("max_actions must be positive")
        self.planner = planner
        self.executor = executor
        self.verifier = verifier or Verifier()
        self.observer = observer
        self.approver = approver
        self.execute = execute
        self.max_steps = max_steps
        self.max_actions = max_actions
        self.log_path = Path(log_path) if log_path else None
        self.session = AgentSession()

    def run(
        self, task: str, *, should_cancel: Callable[[], bool] | None = None
    ) -> AgentSession:
        s = self.session
        s.task = task
        for step in range(1, self.max_steps + 1):
            s.steps = step
            try:
                before = self._observe(step)
                if self.execute and step > 1 and self._cancelled(should_cancel):
                    return self._finish(SessionStatus.CANCELLED, "cancelled")
                plan = self.planner.plan(
                    task, before, previous=list(s.results), step=step
                )
            except AmbiguousTaskError as exc:
                s.errors.append(str(exc))
                return self._finish(SessionStatus.FAILED, str(exc))
            except (AdbError, OSError, ComparisonError) as exc:
                s.errors.append(str(exc))
                return self._finish(SessionStatus.FAILED, str(exc))
            # Non-action statuses never reach approval/execution, in either
            # mode. task_impossible = cannot complete with the current
            # observation/capabilities, not permanently impossible.
            if plan.status != "action_available":
                s.planned_action_types = []
                mapping = {
                    "task_completed": (
                        SessionStatus.COMPLETED,
                        "task already completed (per planner observation)",
                    ),
                    "more_information_required": (
                        SessionStatus.UNCERTAIN,
                        "more information required",
                    ),
                    "task_impossible": (
                        SessionStatus.FAILED,
                        (
                            "task cannot be completed with the current "
                            "observation or available capabilities "
                            "(not necessarily permanently impossible)"
                        ),
                    ),
                }
                status, default_msg = mapping[plan.status]
                detail = (getattr(plan, "reasoning", "") or "").strip()
                return self._finish(
                    status, f"{default_msg}: {detail}" if detail else default_msg
                )
            if not self.execute:
                s.planned_action_types = [a.type for a in plan.actions]
                return self._finish(
                    SessionStatus.DRY_RUN,
                    f"dry-run: {'; '.join(describe_action(a) for a in plan.actions)}",
                )
            # Validate against controller bounds (refreshed from device at observe time in CLI wiring).
            w, h = (
                self.executor.controller.device.width,
                self.executor.controller.device.height,
            )
            try:
                validate_plan(plan, w, h, max_actions=self.max_actions)
            except (ValueError, TypeError) as exc:
                s.errors.append(str(exc))
                return self._finish(SessionStatus.FAILED, str(exc))
            s.planned_action_types = [a.type for a in plan.actions]
            if self.approver is None or not self.approver(plan, False):
                return self._finish(SessionStatus.REJECTED, "plan not approved")
            for a in plan.actions:
                if sensitivity_of(a) in ("sensitive", "uncertain") and (
                    self.approver is None or not self.approver(plan, True)
                ):
                    return self._finish(
                        SessionStatus.REJECTED,
                        f"sensitive/uncertain action not separately confirmed: {describe_action(a)}",
                    )
            results = self.executor.execute_plan(plan, should_cancel=should_cancel)
            s.results.extend(results)
            if any(r.status == "cancelled" for r in results):
                return self._finish(
                    SessionStatus.CANCELLED, "cancelled during execution"
                )
            if any(r.status == "failed" for r in results):
                err = next(
                    (r.error for r in results if r.status == "failed"), "action failed"
                )
                s.errors.append(err or "action failed")
                return self._finish(SessionStatus.FAILED, err or "action failed")
            try:
                after = self._observe(step)
            except (AdbError, OSError, ComparisonError) as exc:
                s.errors.append(str(exc))
                return self._finish(
                    SessionStatus.UNCERTAIN, f"could not re-observe: {exc}"
                )
            comp = None
            if before.screenshot and after.screenshot:
                try:
                    comp = compare_images(before.screenshot.path, after.screenshot.path)
                except (ComparisonError, OSError):
                    comp = None
            v = self.verifier.verify(plan, before, after, comp)
            s.verifications.append(v)
            if v.status == "failure":
                return self._finish(SessionStatus.FAILED, v.reason)
            if v.status == "uncertain":
                return self._finish(SessionStatus.UNCERTAIN, v.reason)
            if plan.is_complete:
                return self._finish(SessionStatus.COMPLETED, "verified")
            # is_complete=False -> next bounded iteration (never retries same plan blindly)
        return self._finish(SessionStatus.FAILED, "maximum steps reached")

    def _observe(self, step):
        return self.observer() if self.observer else observe_screen(hierarchy=True)

    @staticmethod
    def _cancelled(fn):
        return bool(fn and fn())

    def _finish(self, status, reason=""):
        s = self.session.finish(status)
        should_record = status in (
            SessionStatus.FAILED,
            SessionStatus.UNCERTAIN,
            SessionStatus.CANCELLED,
        )
        if should_record and reason and reason not in s.errors:
            s.errors.append(reason)
        self._log()
        return s

    def _log(self):
        if not self.log_path:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(self.session.log_record()) + "\n")
        except OSError:
            pass  # logging must never break the loop
