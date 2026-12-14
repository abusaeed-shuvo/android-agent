#!/usr/bin/env python3
"""Model-independent planner interface + deterministic mock planner.

A Phase 4 LLM planner implements ``Planner.plan`` and returns the same
``Plan``; the agent loop never needs rewriting. The mock planner understands
only a tiny, explicit grammar and raises ``AmbiguousTaskError`` for anything
else -- it does not pretend to understand free natural language.
"""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from agent.models import ActionResult, AgentAction, Plan, VerificationCondition
from vision.models import ScreenObservation


class AmbiguousTaskError(ValueError):
    """Task cannot be safely interpreted by this planner."""


@runtime_checkable
class Planner(Protocol):
    name: str

    def plan(
        self,
        task: str,
        observation: ScreenObservation,
        *,
        previous: list[ActionResult] | None = None,
        step: int = 0,
    ) -> Plan: ...


_HOME = {"go home", "home", "open home", "press home"}
_BACK = {"go back", "back", "press back"}
_ENTER = {"enter", "press enter", "confirm"}
_APP_SWITCH = {"recent apps", "app switch", "switch apps", "press app_switch"}
_SENSITIVE_WORDS = (
    "send",
    "delete",
    "buy",
    "pay",
    "purchase",
    "publish",
    "submit",
    "password",
    "remove",
    "post",
)


def _find_element(obs: ScreenObservation, needle: str):
    # Hierarchy elements only: OCR/visual text must never become a mock tap.
    n = needle.strip().lower()
    for el in obs.elements:
        if el.source != "hierarchy":
            continue
        if (
            n in (el.text or "").lower() or n in (el.content_description or "").lower()
        ) and el.bounds is not None:
            return el
    return None


class DeterministicMockPlanner:
    """Tiny explicit grammar; everything else is ambiguous (rejected)."""

    name = "deterministic-mock"

    def plan(self, task, observation, *, previous=None, step=0):
        text = " ".join((task or "").split()).strip()
        low = text.lower()
        if not text:
            raise AmbiguousTaskError("Empty task")
        if low in _HOME:
            return self._simple(
                task,
                "Go to the home screen",
                AgentAction(type="press_key", key="HOME", sensitive=False),
                verification=[VerificationCondition(kind="screen_changed")],
            )
        if low in _BACK:
            return self._simple(
                task,
                "Go back",
                AgentAction(type="press_key", key="BACK", sensitive=False),
            )
        if low in _ENTER:
            return self._simple(
                task, "Press ENTER", AgentAction(type="press_key", key="ENTER")
            )
        if low in _APP_SWITCH:
            return self._simple(
                task,
                "Show recent apps",
                AgentAction(
                    type="press_key",
                    key="APP_SWITCH",
                    sensitive=False,
                    description="recent apps",
                ),
            )
        m = re.match(r"(?i)^type\s+(.+)$", text)
        if m:
            payload = m.group(1).strip().strip("\"'")
            if not payload:
                raise AmbiguousTaskError("Nothing to type")
            sens = any(w in payload.lower() for w in _SENSITIVE_WORDS)
            return Plan(
                reasoning="Explicit 'type <text>' instruction",
                actions=[AgentAction(type="type_text", text=payload)],
                expected_outcome="Typed text entered into the focused field (unverified content)",
                verification=[VerificationCondition(kind="screen_changed")],
                requires_confirmation=sens,
                planner=self.name,
            )
        m = re.match(r"(?i)^tap\s+(?:on\s+)?(.+)$", text) or re.match(
            r"(?i)^press\s+(?:on\s+)?(.+)$", text
        )
        if m:
            label = m.group(1).strip()
            el = _find_element(observation, label)
            if el is None or el.bounds is None:
                raise AmbiguousTaskError(
                    f"No visible element matching {label!r}; cannot safely tap"
                )
            sens = any(w in label.lower() for w in _SENSITIVE_WORDS)
            cx, cy = el.bounds.center_x, el.bounds.center_y
            return Plan(
                reasoning=f"Tap visible element {label!r}",
                actions=[
                    AgentAction(
                        type="tap", x=cx, y=cy, label=el.label or label, sensitive=sens
                    )
                ],
                expected_outcome=f"Element {label!r} activated",
                verification=[
                    VerificationCondition(kind="expected_element", value=label)
                ],
                requires_confirmation=sens,
                planner=self.name,
            )
        m = re.match(
            r"(?i)^swipe\s+(up|down|left|right)(?:\s+for\s+([0-9.]+)\s*(s|ms))?$", low
        )
        if m:
            w, h = self._dims(observation)
            d = m.group(1)
            dur = (
                int(float(m.group(2)) * (1 if m.group(3) == "ms" else 1000))
                if m.group(2)
                else 300
            )
            swipes = {
                "up": (w // 2, int(h * 0.75), w // 2, int(h * 0.25)),
                "down": (w // 2, int(h * 0.25), w // 2, int(h * 0.75)),
                "left": (int(w * 0.8), h // 2, int(w * 0.2), h // 2),
                "right": (int(w * 0.2), h // 2, int(w * 0.8), h // 2),
            }
            x1, y1, x2, y2 = swipes[d]
            return self._simple(
                task,
                f"Swipe {d}",
                AgentAction(
                    type="swipe",
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    duration_ms=dur,
                    sensitive=False,
                ),
                verification=[VerificationCondition(kind="screen_changed")],
            )
        m = re.match(r"(?i)^wait(?:\s+for)?\s+([0-9.]+)\s*(s|sec|seconds)?$", low)
        if m:
            secs = float(m.group(1))
            return self._simple(
                task,
                f"Wait {secs}s",
                AgentAction(type="wait", seconds=secs, sensitive=False),
                verification=[VerificationCondition(kind="screen_unchanged")],
            )
        raise AmbiguousTaskError(
            f"Deterministic planner cannot interpret {task!r}. Supported: 'go home','go back','press enter','recent apps','type <text>','tap <visible label>','swipe up|down|left|right','wait <n>s'. A real planner is Phase 4."
        )

    @staticmethod
    def _dims(obs):
        d = obs.device
        return (d.width or 1080, d.height or 2400) if d else (1080, 2400)

    def _simple(self, task, desc, action, *, verification=None):
        return Plan(
            reasoning=desc,
            actions=[action],
            expected_outcome=desc,
            verification=verification or [],
            planner=self.name,
        )
