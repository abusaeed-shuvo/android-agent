"""Dry-run plan display in agent.cli: details shown, typed text never shown."""

import pytest

from agent import cli
from agent.cli import (
    _CapturingPlanner,
    _redact_task,
    format_action_details,
    format_plan_details,
)
from agent.models import AgentAction, Plan

SECRET = "Tr0ub4dorSecret99"


def test_tap_shows_coordinates_label_sensitivity_and_confirmation():
    line = format_action_details(
        AgentAction(type="tap", x=540, y=1200, label="Settings", sensitive=False), 1
    )
    assert "1. tap" in line
    assert "x=540" in line and "y=1200" in line
    assert "label='Settings'" in line
    assert "sensitivity=not_sensitive" in line
    assert "confirmation=not_required" in line


def test_unlabelled_and_sensitive_taps_require_confirmation():
    line = format_action_details(AgentAction(type="tap", x=10, y=20), 2)
    assert "sensitivity=uncertain" in line
    assert "confirmation=required" in line
    line = format_action_details(
        AgentAction(type="tap", x=10, y=20, label="Send", sensitive=False), 1
    )
    assert "sensitivity=sensitive" in line
    assert "confirmation=required" in line


@pytest.mark.parametrize(
    "coords,direction",
    [
        ((540, 1800, 540, 900), "up"),
        ((540, 600, 540, 1800), "down"),
        ((864, 1200, 216, 1200), "left"),
        ((216, 1200, 864, 1200), "right"),
        ((0, 0, 100, 100), "custom"),
        ((540, 1200, 540, 1200), "none"),
    ],
)
def test_swipe_shows_endpoints_direction_and_duration(coords, direction):
    x1, y1, x2, y2 = coords
    line = format_action_details(
        AgentAction(
            type="swipe", x1=x1, y1=y1, x2=x2, y2=y2, duration_ms=450, sensitive=False
        ),
        1,
    )
    assert f"({x1},{y1})->({x2},{y2})" in line
    assert f"direction={direction}" in line
    assert "duration_ms=450" in line
    assert "confirmation=not_required" in line


def test_type_text_shows_only_length_and_never_value_or_description():
    line = format_action_details(
        AgentAction(type="type_text", text=SECRET, description=f"typing {SECRET}"),
        3,
    )
    assert "3. type_text" in line
    assert f"text_length={len(SECRET)} chars" in line
    assert "(redacted)" in line
    assert SECRET not in line
    assert "sensitivity=uncertain" in line
    assert "confirmation=required" in line


def test_press_key_and_wait_details():
    key_line = format_action_details(
        AgentAction(type="press_key", key="home", sensitive=False), 1
    )
    assert "press_key" in key_line and "key=HOME" in key_line
    assert "confirmation=not_required" in key_line
    enter_line = format_action_details(AgentAction(type="press_key", key="ENTER"), 2)
    assert "key=ENTER" in enter_line
    assert "confirmation=required" in enter_line
    wait_line = format_action_details(
        AgentAction(type="wait", seconds=2.5, sensitive=False), 3
    )
    assert "wait" in wait_line and "seconds=2.5" in wait_line
    assert "confirmation=not_required" in wait_line


def test_plan_details_show_plan_confirmation_and_no_free_text():
    plan = Plan(
        reasoning=f"because {SECRET}",
        expected_outcome=f"outcome {SECRET}",
        actions=[
            AgentAction(type="press_key", key="HOME", sensitive=False),
            AgentAction(type="type_text", text=SECRET),
        ],
    )
    lines = format_plan_details(plan)
    out = "\n".join(lines)
    assert lines[0].startswith("Planned actions (dry-run")
    assert "Plan requires_confirmation: true" in out
    assert SECRET not in out
    assert lines[2].startswith("  1. press_key")
    assert lines[3].startswith("  2. type_text")
    calm = Plan(actions=[AgentAction(type="wait", seconds=1, sensitive=False)])
    assert "Plan requires_confirmation: false" in "\n".join(format_plan_details(calm))


def test_redact_task():
    assert _redact_task("type hello") == "type <redacted>"
    assert _redact_task("TYPE hello") == "type <redacted>"
    assert _redact_task("go home") == "go home"
    assert _redact_task("  wait 2s  ") == "wait 2s"


class _FakePlanner:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def plan(self, task, observation, *, previous=None, step=0):
        self.calls += 1
        return Plan(actions=[AgentAction(type="wait", seconds=1, sensitive=False)])


def test_capturing_planner_forwards_once_and_delegates():
    fake = _FakePlanner()
    wrapper = _CapturingPlanner(fake)
    plan = wrapper.plan("wait 1s", None)
    assert fake.calls == 1
    assert wrapper.last_plan is plan
    assert wrapper.name == "fake"


def _run_cli(capsys, *argv):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(list(argv))
    return excinfo.value.code, capsys.readouterr().out


def test_dry_run_type_task_never_prints_secret(capsys):
    code, out = _run_cli(capsys, f"type {SECRET}", "--no-log")
    assert code == 0
    assert SECRET not in out
    assert "type <redacted>" in out
    assert f"text_length={len(SECRET)} chars" in out
    assert "confirmation=required" in out
    assert "Planned actions (dry-run" in out


def test_dry_run_swipe_wait_and_key_details(capsys):
    code, out = _run_cli(capsys, "swipe up", "--no-log")
    assert code == 0
    assert "swipe" in out and "direction=up" in out and "duration_ms=300" in out
    assert "confirmation=not_required" in out
    code, out = _run_cli(capsys, "wait 2s", "--no-log")
    assert code == 0
    assert "wait" in out and "seconds=2.0" in out
    code, out = _run_cli(capsys, "press enter", "--no-log")
    assert code == 0
    assert "press_key" in out and "key=ENTER" in out
    assert "confirmation=required" in out
    code, out = _run_cli(capsys, "go home", "--no-log")
    assert code == 0
    assert "key=HOME" in out and "confirmation=not_required" in out


def test_dry_run_ambiguous_task_fails_without_plan_section(capsys):
    code, out = _run_cli(capsys, "delete all photos", "--no-log")
    assert code == 1
    assert "Planned actions" not in out


def test_capturing_planner_keeps_observation_on_rejection():
    """--show-visual needs the observation even when planning is rejected."""
    from agent.planner import AmbiguousTaskError, DeterministicMockPlanner
    from vision.models import DeviceSummary, ScreenObservation

    wrapper = _CapturingPlanner(DeterministicMockPlanner())
    obs = ScreenObservation.now(device=DeviceSummary(width=1080, height=2400))
    with pytest.raises(AmbiguousTaskError):
        wrapper.plan("tap MissingLabelXYZ", obs)
    assert wrapper.last_observation is obs
    assert wrapper.last_plan is None
