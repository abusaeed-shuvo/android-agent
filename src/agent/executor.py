#!/usr/bin/env python3
"""Execute approved, validated actions through the existing ADBController.

No retries, no arbitrary commands: every action is re-validated immediately
before it runs against the controller's current display bounds.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from agent.models import ActionResult, AgentAction, Plan, validate_action
from control.adb_controller import ADBController


class Executor:
    def __init__(
        self, controller: ADBController, *, sleep: Callable[[float], None] = time.sleep
    ):
        self.controller = controller
        self._sleep = sleep

    @property
    def dry_run(self):
        return self.controller.dry_run

    def execute_plan(
        self, plan: Plan, *, should_cancel: Callable[[], bool] | None = None
    ) -> list[ActionResult]:
        # Hard guard: non-action statuses must never reach device actions,
        # even if a future caller forgets to branch on plan.status.
        if plan.status != "action_available":
            return [
                ActionResult(
                    index=i,
                    action_type=a.type,
                    status="failed",
                    error=f"non-action plan status {plan.status!r} must not execute",
                )
                for i, a in enumerate(plan.actions)
            ]
        results = []
        for i, action in enumerate(plan.actions):
            if should_cancel and should_cancel():
                results.append(
                    ActionResult(
                        index=i,
                        action_type=action.type,
                        status="cancelled",
                        error="cancelled before execution",
                    )
                )
                for j, rest in enumerate(plan.actions[i + 1 :], start=i + 1):
                    results.append(
                        ActionResult(
                            index=j, action_type=rest.type, status="not_executed"
                        )
                    )
                break
            try:
                validate_action(
                    action, self.controller.device.width, self.controller.device.height
                )
                self._run(action)
            except Exception as exc:  # noqa: BLE001 - stop on any failure; never retry
                results.append(
                    ActionResult(
                        index=i,
                        action_type=action.type,
                        status="failed",
                        error=str(exc),
                    )
                )
                for j, rest in enumerate(plan.actions[i + 1 :], start=i + 1):
                    results.append(
                        ActionResult(
                            index=j, action_type=rest.type, status="not_executed"
                        )
                    )
                break
            results.append(
                ActionResult(index=i, action_type=action.type, status="success")
            )
        return results

    def _run(self, a: AgentAction):
        if a.type == "tap":
            self.controller.tap(a.x, a.y)  # type: ignore[arg-type]
        elif a.type == "swipe":
            self.controller.swipe(a.x1, a.y1, a.x2, a.y2, duration=a.duration_ms)  # type: ignore[arg-type]
        elif a.type == "type_text":
            self.controller.text(a.text or "")
        elif a.type == "press_key":
            self.controller.key((a.key or "").upper())
        elif a.type == "wait":
            self._sleep(a.seconds or 0)
