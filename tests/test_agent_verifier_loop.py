from unittest.mock import MagicMock

from agent.agent import AndroidAgent
from agent.executor import Executor
from agent.models import AgentAction, Plan, VerificationCondition
from agent.planner import DeterministicMockPlanner
from agent.verifier import Verifier
from control.adb_controller import ADBController
from vision.comparison import ScreenshotComparison
from vision.models import Bounds, DeviceSummary, ScreenObservation, UiElement


def obs(texts=None, path=None):
    els = [
        UiElement(text=t, bounds=Bounds(left=0, top=0, right=10, bottom=10))
        for t in (texts or [])
    ]
    return ScreenObservation.now(
        device=DeviceSummary(width=1080, height=2400),
        elements=els,
        screenshot={"path": path, "width": 1080, "height": 2400} if path else None,
    )


def comp(changed):
    return ScreenshotComparison(
        changed=changed,
        changed_pixel_percentage=5.0 if changed else 0.0,
        mean_absolute_difference=1.0,
    )


def plan(conds, actions=None):
    return Plan(
        actions=actions or [AgentAction(type="press_key", key="HOME", sensitive=False)],
        verification=conds,
    )


def test_expected_text_and_element_present_and_absent():
    v = Verifier()
    assert (
        v.verify(
            plan([VerificationCondition(kind="expected_text", value="Settings")]),
            obs(),
            obs(["Settings"]),
            comp(True),
        ).status
        == "success"
    )
    assert (
        v.verify(
            plan([VerificationCondition(kind="expected_element", value="Settings")]),
            obs(),
            obs(["Other"]),
            comp(True),
        ).status
        == "failure"
    )


def test_changed_screenshot_does_not_prove_success():
    v = Verifier()
    r = v.verify(
        plan([VerificationCondition(kind="expected_text", value="Settings")]),
        obs(),
        obs(["Other"]),
        comp(True),
    )
    assert r.status == "failure" and r.screen_changed is True
    r2 = v.verify(plan([]), obs(), obs(), comp(True))
    assert r2.status == "uncertain"


def test_uncertain_when_no_elements_or_no_comparison():
    v = Verifier()
    assert (
        v.verify(
            plan([VerificationCondition(kind="expected_text", value="X")]),
            obs(),
            obs(),
            comp(True),
        ).status
        == "uncertain"
    )
    assert (
        v.verify(
            plan([VerificationCondition(kind="screen_changed")]), obs(), obs(), None
        ).status
        == "uncertain"
    )


class FakePlanner:
    name = "fake"

    def __init__(self, p):
        self.p = p
        self.calls = 0

    def plan(self, task, observation, *, previous=None, step=0):
        self.calls += 1
        return self.p


class FakeController:
    pass


def make_agent(p, afters, approver=None, fail=False):
    ctrl = ADBController(dry_run=False, client=MagicMock())
    if fail:
        ctrl.client.shell.side_effect = Exception("adb boom")
    seq = iter(afters)
    agent = AndroidAgent(
        FakePlanner(p),
        Executor(ctrl),
        Verifier(),
        observer=lambda: next(seq),
        approver=approver,
        execute=True,
    )
    return agent, ctrl


def test_loop_success():
    p = Plan(
        actions=[AgentAction(type="tap", x=5, y=5, label="Settings")],
        verification=[VerificationCondition(kind="expected_element", value="Settings")],
    )
    agent, ctrl = make_agent(
        p, [obs(), obs(["Settings"])], approver=lambda pl, sens: True
    )
    s = agent.run("tap Settings")
    assert (
        s.status.value == "completed"
        and ctrl.client.shell.call_count == 1
        and len(s.verifications) == 1
    )


def test_loop_failed_action_no_retry():
    p = Plan(
        actions=[AgentAction(type="tap", x=5, y=5, label="Settings")],
        verification=[VerificationCondition(kind="screen_changed")],
    )
    agent, ctrl = make_agent(
        p, [obs(), obs()], approver=lambda pl, sens: True, fail=True
    )
    s = agent.run("tap Settings")
    assert s.status.value == "failed" and ctrl.client.shell.call_count == 1


def test_loop_failed_and_uncertain_verification_stop():
    p = Plan(
        actions=[AgentAction(type="press_key", key="HOME", sensitive=False)],
        verification=[VerificationCondition(kind="expected_text", value="Settings")],
    )
    agent, _ = make_agent(p, [obs(), obs(["Other"])], approver=lambda pl, sens: True)
    assert agent.run("go home").status.value == "failed"
    agent2, _ = make_agent(p, [obs(), obs()], approver=lambda pl, sens: True)
    assert agent2.run("go home").status.value == "uncertain"


def test_no_execution_without_approval_and_sensitive_reconfirmation():
    p = Plan(
        actions=[AgentAction(type="tap", x=5, y=5, label="Send")],
        verification=[VerificationCondition(kind="screen_changed")],
    )
    agent, ctrl = make_agent(
        p, [obs(), obs()], approver=lambda pl, sens: not sens
    )  # approves plan, rejects sensitive
    s = agent.run("send")
    assert s.status.value == "rejected" and ctrl.client.shell.call_count == 0
    agent2, ctrl2 = make_agent(p, [obs(), obs()], approver=lambda pl, sens: False)
    assert (
        agent2.run("send").status.value == "rejected"
        and ctrl2.client.shell.call_count == 0
    )


def test_max_steps_bounds_multistep_loop():
    p = Plan(
        actions=[AgentAction(type="press_key", key="HOME", sensitive=False)],
        verification=[VerificationCondition(kind="screen_changed")],
        is_complete=False,
    )
    ctrl = ADBController(dry_run=False, client=MagicMock())
    calls = {"n": 0}

    def observer():
        calls["n"] += 1
        return obs(path=f"/tmp/x{calls['n']}.png")

    # comparison will fail (files missing) -> screen_changed uncertain -> stops; assert bounded, no infinite loop
    agent = AndroidAgent(
        FakePlanner(p),
        Executor(ctrl),
        Verifier(),
        observer=observer,
        approver=lambda pl, sens: True,
        execute=True,
        max_steps=3,
    )
    s = agent.run("loop")
    assert s.steps <= 3 and s.status.value in ("uncertain", "failed")


def test_dry_run_agent_never_calls_device():
    ctrl = ADBController(dry_run=True, client=MagicMock())
    agent = AndroidAgent(
        DeterministicMockPlanner(),
        Executor(ctrl),
        Verifier(),
        observer=lambda: obs(),
        execute=False,
    )
    s = agent.run("go home")
    assert s.status.value == "dry_run" and ctrl.client.shell.call_count == 0


def test_session_log_record_has_no_typed_text(tmp_path):
    ctrl = ADBController(dry_run=True, client=MagicMock())
    log = tmp_path / "agent.jsonl"
    agent = AndroidAgent(
        DeterministicMockPlanner(),
        Executor(ctrl),
        Verifier(),
        observer=lambda: obs(),
        execute=False,
        log_path=log,
    )
    agent.run("type secret123")
    rec = agent.session.log_record()
    assert "secret123" not in str(rec) and log.exists()
