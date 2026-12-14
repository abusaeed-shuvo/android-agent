import pytest
from pydantic import ValidationError

from agent.models import (
    AgentAction,
    Plan,
    PlanValidationError,
    VerificationCondition,
    describe_action,
    sensitivity_of,
    validate_plan,
)
from agent.planner import AmbiguousTaskError, DeterministicMockPlanner
from vision.models import Bounds, DeviceSummary, ScreenObservation, UiElement


def obs(elements=None):
    return ScreenObservation.now(
        device=DeviceSummary(width=1080, height=2400), elements=elements or []
    )


def test_valid_plans_for_supported_tasks():
    p = DeterministicMockPlanner()
    assert p.plan("go home", obs()).actions[0].key == "HOME"
    assert p.plan("type hello world", obs()).actions[0].text == "hello world"
    el = UiElement(text="Settings", bounds=Bounds(left=0, top=0, right=100, bottom=100))
    plan = p.plan("tap Settings", obs([el]))
    assert (plan.actions[0].x, plan.actions[0].y) == (50, 50)


def test_empty_ambiguous_and_missing_element_rejected():
    p = DeterministicMockPlanner()
    for t in [
        "",
        "Open Settings and turn on Wi-Fi",
        "delete all photos",
        "tap Nonexistent",
    ]:
        with pytest.raises(AmbiguousTaskError):
            p.plan(t, obs())


def test_malformed_unsupported_and_oversized_rejected():
    with pytest.raises(ValidationError):
        AgentAction(type="press_key", key="POWER")
    with pytest.raises(ValidationError):
        AgentAction(type="tap", x=1)  # missing y
    with pytest.raises(ValidationError):
        AgentAction(type="type_text", text="x" * 501)
    with pytest.raises(ValidationError):
        AgentAction(type="wait", seconds=999)
    with pytest.raises(ValidationError):
        AgentAction.model_validate({"type": "tap", "x": 1, "y": 2, "shell": "rm -rf /"})
    with pytest.raises(ValidationError):
        Plan(actions=[])  # action_available default requires >=1 action
    with pytest.raises(PlanValidationError):
        validate_plan(Plan(status="task_completed", actions=[]), 1080, 2400)
    big = Plan(actions=[AgentAction(type="wait", seconds=1) for _ in range(3)])
    with pytest.raises(PlanValidationError):
        validate_plan(big, 1080, 2400, max_actions=2)


def test_coordinate_and_duration_validation():
    with pytest.raises(PlanValidationError):
        validate_plan(Plan(actions=[AgentAction(type="tap", x=9999, y=10)]), 1080, 2400)
    with pytest.raises((ValidationError, PlanValidationError)):
        AgentAction(type="swipe", x1=0, y1=0, x2=10, y2=10, duration_ms=999999)
    with pytest.raises(ValidationError):
        VerificationCondition(kind="expected_text")


def test_sensitivity_tiers_and_redaction():
    assert (
        sensitivity_of(AgentAction(type="tap", x=1, y=1, label="Send", sensitive=False))
        == "sensitive"
    )  # keyword wins
    assert sensitivity_of(AgentAction(type="tap", x=1, y=1)) == "uncertain"
    assert (
        sensitivity_of(AgentAction(type="type_text", text="secret123")) == "uncertain"
    )
    assert sensitivity_of(AgentAction(type="press_key", key="ENTER")) == "uncertain"
    assert (
        sensitivity_of(AgentAction(type="press_key", key="HOME", sensitive=False))
        == "not_sensitive"
    )
    assert sensitivity_of(AgentAction(type="wait", seconds=1)) == "not_sensitive"
    d = describe_action(AgentAction(type="type_text", text="secret123"))
    assert "secret123" not in d and "9 chars" in d


def test_sensitive_type_text_escalates():
    p = DeterministicMockPlanner().plan("type send this now", obs())
    assert p.needs_confirmation and sensitivity_of(p.actions[0]) == "sensitive"
