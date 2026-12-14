from unittest.mock import MagicMock

from agent.executor import Executor
from agent.models import AgentAction, Plan
from control.adb_controller import ADBController
from device.adb import AdbError


def ctrl(dry=True):
    c = ADBController(dry_run=dry, client=MagicMock())
    return c


def test_dry_run_and_explicit_execution_mapping():
    c = ctrl(True)
    ex = Executor(c, sleep=lambda s: None)
    plan = Plan(
        actions=[
            AgentAction(type="press_key", key="HOME"),
            AgentAction(type="tap", x=10, y=20, label="OK"),
            AgentAction(type="type_text", text="hi there"),
            AgentAction(type="swipe", x1=0, y1=0, x2=5, y2=5, duration_ms=100),
            AgentAction(type="wait", seconds=0.1),
        ]
    )
    res = ex.execute_plan(plan)
    assert all(r.status == "success" for r in res)
    c2 = ctrl(False)
    ex2 = Executor(c2, sleep=lambda s: None)
    ex2.execute_plan(
        Plan(
            actions=[
                AgentAction(type="tap", x=10, y=20),
                AgentAction(type="press_key", key="BACK"),
            ]
        )
    )
    assert c2.client.shell.call_count == 2


def test_invalid_key_and_coordinates_rejected_without_call():
    c = ctrl(False)
    # Bypass constructor via object mutation of a validated action is impossible; test executor validation:
    a = AgentAction(type="tap", x=10, y=20, label="OK")
    a.x = 99999  # simulate out-of-bounds forged after construction
    res = Executor(c).execute_plan(Plan(actions=[a]))
    assert res[0].status == "failed" and c.client.shell.call_count == 0


def test_adb_failure_stops_no_retry():
    c = ctrl(False)
    c.client.shell.side_effect = AdbError("boom")
    plan = Plan(
        actions=[
            AgentAction(type="tap", x=10, y=20, label="OK"),
            AgentAction(type="tap", x=30, y=40, label="OK"),
        ]
    )
    res = Executor(c).execute_plan(plan)
    assert [r.status for r in res] == ["failed", "not_executed"]
    assert c.client.shell.call_count == 1


def test_cancellation_between_actions():
    c = ctrl(False)
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 1

    plan = Plan(
        actions=[
            AgentAction(type="tap", x=10, y=20, label="OK"),
            AgentAction(type="tap", x=30, y=40, label="OK"),
        ]
    )
    res = Executor(c).execute_plan(plan, should_cancel=cancel)
    assert [r.status for r in res] == [
        "success",
        "cancelled",
    ] and c.client.shell.call_count == 1
