#!/usr/bin/env python3
"""Structured agent models: task, action allowlist, plan, results, session.

Model-independent (Phase 4 adds a real planner behind this interface). An
action is only ever tap/swipe/type_text/press_key/wait -- arbitrary shell
commands or code are rejected. Typed text is never put into results/logs.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control.adb_controller import ALLOWED_KEYS, validate_swipe_duration
from vision.models import validate_coordinates

ActionType = Literal["tap", "swipe", "type_text", "press_key", "wait"]
VerificationStatus = Literal["success", "failure", "uncertain"]
Sensitivity = Literal["sensitive", "not_sensitive", "uncertain"]
# Planner outcome. Only "action_available" may carry actions / reach the
# executor. "task_impossible" means cannot be completed with the current
# observation or available capabilities -- not permanently impossible.
PlanStatus = Literal[
    "action_available",
    "task_completed",
    "more_information_required",
    "task_impossible",
]
ConditionKind = Literal[
    "expected_text", "expected_element", "screen_changed", "screen_unchanged"
]
MAX_TEXT_LENGTH = 500
MAX_WAIT_SECONDS = 30.0
DEFAULT_MAX_ACTIONS = 10
DEFAULT_MAX_STEPS = 5
_SENS = frozenset(
    {
        "send",
        "sent",
        "delete",
        "remove",
        "buy",
        "pay",
        "payment",
        "purchase",
        "checkout",
        "publish",
        "submit",
        "post",
        "confirm",
        "password",
        "security",
        "logout",
        "sign out",
        "transfer",
        "order",
    }
)


class PlanValidationError(ValueError):
    """A proposed plan failed validation and must not be executed."""


class SessionStatus(StrEnum):
    CREATED = "created"
    DRY_RUN = "dry_run"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class AgentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: ActionType
    x: int | None = None
    y: int | None = None
    x1: int | None = None
    y1: int | None = None
    x2: int | None = None
    y2: int | None = None
    duration_ms: int = 300
    text: str | None = None
    key: str | None = None
    seconds: float | None = None
    label: str = ""
    sensitive: bool | None = None
    description: str = ""

    @model_validator(mode="after")
    def _check(self):
        if self.type == "tap" and (self.x is None or self.y is None):
            raise ValueError("tap requires x and y")
        if self.type == "swipe":
            if None in (self.x1, self.y1, self.x2, self.y2):
                raise ValueError("swipe requires x1,y1,x2,y2")
            validate_swipe_duration(self.duration_ms)
        if self.type == "type_text":
            if not self.text:
                raise ValueError("type_text requires non-empty text")
            if len(self.text) > MAX_TEXT_LENGTH:
                raise ValueError(f"type_text exceeds {MAX_TEXT_LENGTH} chars")
            if "\n" in self.text or "\r" in self.text:
                raise ValueError(
                    "type_text cannot contain newlines; use press_key ENTER"
                )
        if self.type == "press_key":
            if self.key is None:
                raise ValueError("press_key requires key")
            if self.key.upper() not in ALLOWED_KEYS:
                raise ValueError(
                    f"Unsupported key: {self.key} (allowed: {', '.join(sorted(ALLOWED_KEYS))})"
                )
        if self.type == "wait" and (
            self.seconds is None or not (0 < self.seconds <= MAX_WAIT_SECONDS)
        ):
            raise ValueError(f"wait requires 0 < seconds <= {MAX_WAIT_SECONDS}")
        return self


def sensitivity_of(a: AgentAction) -> Sensitivity:
    """Explicit flags / keywords win; type_text, ENTER, unlabelled taps are uncertain."""
    hay = f"{a.label} {a.description}".lower()
    if a.type == "type_text" and a.text and any(w in a.text.lower() for w in _SENS):
        return "sensitive"
    if any(w in hay for w in _SENS):
        return "sensitive"
    if a.sensitive is True:
        return "sensitive"
    if a.type == "type_text":
        return "uncertain"
    if a.type == "press_key" and (a.key or "").upper() == "ENTER":
        return "uncertain"
    if a.type == "tap" and not a.label:
        return "uncertain"
    if a.sensitive is False:
        return "not_sensitive"
    if a.type in ("wait", "swipe") or a.key:
        return "not_sensitive"
    return "uncertain"


def validate_action(a: AgentAction, width: int, height: int) -> AgentAction:
    if width <= 0 or height <= 0:
        raise PlanValidationError(f"Invalid display dimensions: {width}x{height}")
    try:
        if a.type == "tap":
            validate_coordinates(a.x, a.y, width, height)  # type: ignore[arg-type]
        elif a.type == "swipe":
            validate_coordinates(a.x1, a.y1, width, height)
            validate_coordinates(a.x2, a.y2, width, height)  # type: ignore[arg-type]
            validate_swipe_duration(a.duration_ms)
        elif a.type == "type_text" and (
            not a.text or len(a.text) > MAX_TEXT_LENGTH or "\n" in a.text
        ):
            raise PlanValidationError("Invalid type_text")
        elif a.type == "press_key" and (a.key or "").upper() not in ALLOWED_KEYS:
            raise PlanValidationError(f"Unsupported key: {a.key}")
        elif a.type == "wait" and (
            a.seconds is None or not (0 < a.seconds <= MAX_WAIT_SECONDS)
        ):
            raise PlanValidationError("Invalid wait")
    except PlanValidationError:
        raise
    except (TypeError, ValueError) as exc:
        raise PlanValidationError(str(exc)) from exc
    return a


class VerificationCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: ConditionKind
    value: str | None = None
    description: str = ""

    @model_validator(mode="after")
    def _check(self):
        if self.kind in ("expected_text", "expected_element") and not self.value:
            raise ValueError(f"{self.kind} requires value")
        return self


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Backward-compatible: mock/manual plans default to action_available.
    status: PlanStatus = "action_available"
    reasoning: str = ""
    actions: list[AgentAction] = Field(default_factory=list)
    expected_outcome: str = ""
    verification: list[VerificationCondition] = Field(default_factory=list)
    requires_confirmation: bool = False
    is_complete: bool = True
    planner: str = "deterministic-mock"

    @model_validator(mode="after")
    def _check_status(self):
        if self.status == "action_available" and not self.actions:
            raise ValueError("action_available plan requires at least one action")
        if self.status != "action_available" and self.actions:
            raise ValueError(f"{self.status} plan must have no actions")
        return self

    @property
    def is_actionable(self) -> bool:
        return self.status == "action_available"

    @property
    def sensitive_actions(self):
        return [a for a in self.actions if sensitivity_of(a) == "sensitive"]

    @property
    def uncertain_actions(self):
        return [a for a in self.actions if sensitivity_of(a) == "uncertain"]

    @property
    def needs_confirmation(self):
        return (
            self.requires_confirmation
            or bool(self.sensitive_actions)
            or bool(self.uncertain_actions)
        )


def validate_plan(
    plan: Plan, width: int, height: int, *, max_actions: int = DEFAULT_MAX_ACTIONS
) -> Plan:
    if max_actions <= 0:
        raise PlanValidationError(f"max_actions must be positive, got {max_actions}")
    if plan.status != "action_available":
        raise PlanValidationError(
            f"Plan with status {plan.status!r} is not executable and must not be validated for execution"
        )
    if not plan.actions:
        raise PlanValidationError("Plan contains no actions")
    if len(plan.actions) > max_actions:
        raise PlanValidationError(
            f"Plan has {len(plan.actions)} actions, exceeding max_actions={max_actions}"
        )
    for a in plan.actions:
        validate_action(a, width, height)
    return plan


def describe_action(a: AgentAction) -> str:
    """One-line description; typed text redacted to its length only."""
    if a.type == "tap":
        s = f"tap at ({a.x}, {a.y})" + (f" [{a.label}]" if a.label else "")
    elif a.type == "swipe":
        s = f"swipe ({a.x1},{a.y1}) -> ({a.x2},{a.y2}) in {a.duration_ms}ms"
    elif a.type == "type_text":
        s = f"type text ({len(a.text or '')} chars, redacted)"
    elif a.type == "press_key":
        s = f"press key {(a.key or '').upper()}"
    else:
        s = f"wait {a.seconds}s"
    sens = sensitivity_of(a)
    if sens != "not_sensitive":
        s += f" [{sens}]"
    if a.description:
        s += f": {a.description}"
    return s


class ActionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int
    action_type: ActionType
    status: Literal["success", "failed", "cancelled", "not_executed"] = "not_executed"
    error: str | None = None


class ConditionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: ConditionKind
    value: str | None = None
    status: VerificationStatus
    detail: str = ""


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: VerificationStatus
    reason: str = ""
    conditions: list[ConditionResult] = Field(default_factory=list)
    screen_changed: bool | None = None


class AgentSession(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(default_factory=lambda: uuid4().hex)
    task: str = ""
    status: SessionStatus = SessionStatus.CREATED
    started_at: str = Field(
        default_factory=lambda: datetime.now().astimezone().isoformat()
    )
    ended_at: str | None = None
    steps: int = 0
    planned_action_types: list[ActionType] = Field(default_factory=list)
    results: list[ActionResult] = Field(default_factory=list)
    verifications: list[VerificationResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    def finish(self, status: SessionStatus):
        self.status = status
        self.ended_at = datetime.now().astimezone().isoformat()
        return self

    def log_record(self) -> dict:
        safe_task = re.sub(r"(?i)^type\s+.+", "type <redacted>", self.task.strip())
        return {
            "session_id": self.session_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "task": safe_task,
            "status": str(self.status),
            "steps": self.steps,
            "planned_action_types": list(self.planned_action_types),
            "action_results": [
                {"type": r.action_type, "status": r.status, "error": r.error}
                for r in self.results
            ],
            "verifications": [
                {"status": v.status, "reason": v.reason} for v in self.verifications
            ],
            "errors": list(self.errors),
        }
