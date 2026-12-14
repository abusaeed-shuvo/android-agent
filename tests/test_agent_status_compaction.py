"""Planner-status + compaction tests: statuses never execute, gate is grounded."""

import json

import pytest

from agent.agent import AndroidAgent
from agent.cli import format_plan_details
from agent.executor import Executor
from agent.llm_planner import (
    LlmPlanner,
    LlmPlannerError,
    compact_observation,
    derive_foreground_package,
)
from agent.models import AgentAction, Plan, PlanValidationError, validate_plan
from agent.planner import DeterministicMockPlanner
from agent.verifier import Verifier
from control.adb_controller import ADBController, Device
from vision.models import Bounds, DeviceSummary, ScreenObservation, UiElement


def envelope(content):
    return json.dumps({"choices": [{"message": {"content": content}}]})


class FakeTransport:
    def __init__(self, body=""):
        self.body = body
        self.posts = []

    def post(self, url, payload, timeout):
        self.posts.append((url, payload, timeout))
        return 200, self.body

    def get(self, url, timeout):
        return 200, "{}"


def obs(elements):
    return ScreenObservation.now(
        device=DeviceSummary(width=1080, height=2400), elements=elements
    )


def el(label, left=100, top=200, right=300, bottom=260, **kw):
    return UiElement(
        text=label,
        bounds=Bounds(left=left, top=top, right=right, bottom=bottom),
        **kw,
    )


SETTINGS = el(
    "Settings", clickable=True, enabled=True, package_name="com.android.settings"
)


def make_plan(status, actions=None, reasoning="r"):
    return Plan(status=status, reasoning=reasoning, actions=actions or [])


def run_agent(plan, *, execute):
    controller = ADBController(dry_run=True, device=Device(width=1080, height=2400))
    calls = []
    for name in ("tap", "swipe", "text", "key"):
        orig = getattr(controller, name)

        def wrap(*a, _n=name, _o=orig, **k):
            calls.append(_n)
            return _o(*a, **k)

        setattr(controller, name, wrap)

    class P:
        name = "fake"

        def plan(self, task, observation, *, previous=None, step=0):
            return plan

    agent = AndroidAgent(
        P(),
        Executor(controller),
        Verifier(),
        observer=lambda: obs([SETTINGS]),
        approver=lambda plan_, sensitive: True,
        execute=execute,
        log_path=None,
    )
    return agent.run("open settings"), calls


def llm(body):
    return LlmPlanner(transport=FakeTransport(body=envelope(body)))


# --- compaction ---------------------------------------------------------


def test_package_derivation_dominant_and_tiebreak():
    o = obs(
        [
            el("a", package_name="com.launcher"),
            el("b", top=300, bottom=360, package_name="com.launcher"),
            el("c", top=400, bottom=460, package_name="com.android.systemui"),
            el("d", top=500, bottom=560),
        ]
    )
    assert derive_foreground_package(o) == "com.launcher"
    assert derive_foreground_package(obs([el("a")])) == "unknown"


def test_compaction_header_counts_and_package():
    o = obs(
        [
            SETTINGS,
            el(
                "Clock",
                top=300,
                bottom=360,
                clickable=True,
                enabled=True,
                package_name="com.android.settings",
            ),
        ]
    )
    text = compact_observation(o)
    assert "screen_size=1080x2400" in text
    assert "foreground_package=com.android.settings" in text
    assert "elements_total=2" in text
    assert "center=200,230" in text


def test_compaction_drops_decorative_and_secret():
    o = obs(
        [
            SETTINGS,
            UiElement(
                bounds=Bounds(left=0, top=0, right=1080, bottom=500),
                class_name="android.widget.ImageView",
            ),
            el("password field", resource_id="com.x:id/password", top=400, bottom=460),
            el("Enter PIN", top=500, bottom=560),
        ]
    )
    text = compact_observation(o)
    assert "Settings" in text
    assert "password" not in text.lower()
    assert "PIN" not in text


def test_compaction_dedup_nested_parent_keeps_clickable_child():
    parent = UiElement(
        text="Settings row",
        bounds=Bounds(left=0, top=170, right=400, bottom=290),
        clickable=False,
        enabled=True,
    )
    o = obs([parent, SETTINGS, SETTINGS.model_copy(deep=True)])
    text = compact_observation(o)
    assert text.count("center=200,230") == 1
    assert "Settings row" not in text


def test_compaction_empty_hierarchy_note():
    text = compact_observation(obs([]))
    assert "no actionable elements" in text
    assert "(none)" in text


def test_compaction_budget_truncation_announced():
    many = [
        el(
            f"Item number {i}",
            top=i * 30,
            bottom=i * 30 + 25,
            clickable=True,
            enabled=True,
        )
        for i in range(50)
    ]
    text = compact_observation(obs(many), max_elements=40, max_chars=1500)
    assert len(text) <= 1500
    assert "omitted" in text and "truncated" in text


def test_compaction_task_boost_is_ordering_only():
    o = obs(
        [
            el("Clock", top=100, bottom=160, clickable=True, enabled=True),
            el("Settings", top=300, bottom=360, clickable=True, enabled=True),
        ]
    )
    text = compact_observation(o, task="open settings")
    assert text.index("Settings") < text.index("Clock")


# --- statuses never execute ---------------------------------------------


@pytest.mark.parametrize(
    "plan_status,session_value",
    [
        ("task_completed", "completed"),
        ("more_information_required", "uncertain"),
        ("task_impossible", "failed"),
    ],
)
@pytest.mark.parametrize("execute", [True, False])
def test_non_action_statuses_never_execute(plan_status, session_value, execute):
    session, calls = run_agent(make_plan(plan_status), execute=execute)
    assert session.status.value == session_value
    assert calls == []
    assert session.results == []
    assert session.planned_action_types == []


def test_task_impossible_message_scopes_current_observation():
    session, _ = run_agent(
        make_plan("task_impossible", reasoning="no target"), execute=True
    )
    reason = " ".join(session.errors)
    assert "current" in reason
    assert "not necessarily permanently" in reason


def test_action_available_still_executes_when_approved():
    action = AgentAction(type="tap", x=200, y=230, label="Settings", sensitive=False)
    session, calls = run_agent(make_plan("action_available", [action]), execute=True)
    assert calls == ["tap"]
    assert session.results and all(r.status == "success" for r in session.results)


def test_executor_hard_guard_blocks_non_action_even_directly():
    controller = ADBController(dry_run=True, device=Device(width=1080, height=2400))
    calls = []
    orig = controller.tap
    controller.tap = lambda *a, **k: (calls.append(a), orig(*a, **k))[1]
    ex = Executor(controller)
    sneaky = Plan.model_construct(
        status="task_completed",
        actions=[AgentAction(type="tap", x=200, y=230)],
    )
    results = ex.execute_plan(sneaky)
    assert calls == []
    assert results and results[0].status == "failed"


def test_validate_plan_rejects_non_action():
    with pytest.raises(PlanValidationError):
        validate_plan(make_plan("task_completed"), 1080, 2400)


def test_mock_planner_backward_compatible_default_status():
    plan = DeterministicMockPlanner().plan("go home", obs([SETTINGS]))
    assert plan.status == "action_available"
    assert plan.actions


def test_cli_format_non_action_statuses():
    for status, needle in [
        ("task_completed", "already completed"),
        ("more_information_required", "more information"),
        ("task_impossible", "not necessarily permanently impossible"),
    ]:
        joined = "\n".join(format_plan_details(make_plan(status)))
        assert status in joined and needle in joined
        assert "no action planned" in joined


# --- LLM planner statuses + gate ----------------------------------------


def model_body(status, actions, reasoning="r"):
    return json.dumps(
        {
            "status": status,
            "reasoning": reasoning,
            "actions": actions,
            "is_complete": True,
        }
    )


@pytest.mark.parametrize(
    "status",
    ["task_completed", "more_information_required", "task_impossible"],
)
def test_llm_non_action_statuses_parse_with_empty_actions(status):
    plan = llm(model_body(status, [])).plan("open settings", obs([SETTINGS]))
    assert plan.status == status
    assert plan.actions == []
    assert plan.is_actionable is False


def test_llm_missing_status_defaults_action_available():
    body = json.dumps(
        {
            "reasoning": "r",
            "actions": [{"type": "tap", "x": 200, "y": 230, "label": "Settings"}],
        }
    )
    plan = llm(body).plan("open settings", obs([SETTINGS]))
    assert plan.status == "action_available"


def test_llm_non_action_with_actions_rejected():
    body = model_body("task_completed", [{"type": "tap", "x": 200, "y": 230}])
    with pytest.raises(LlmPlannerError):
        llm(body).plan("open settings", obs([SETTINGS]))


def test_gate_rejects_invented_tap_centre():
    body = model_body(
        "action_available",
        [{"type": "tap", "x": 999, "y": 999, "label": "Settings"}],
    )
    with pytest.raises(LlmPlannerError, match="grounding gate"):
        llm(body).plan("open settings", obs([SETTINGS]))


def test_gate_rejects_generic_home_for_unrelated_task():
    body = model_body("action_available", [{"type": "press_key", "key": "HOME"}])
    with pytest.raises(LlmPlannerError, match="grounding gate"):
        llm(body).plan("open settings", obs([SETTINGS]))


def test_gate_allows_home_when_task_asks():
    body = model_body("action_available", [{"type": "press_key", "key": "HOME"}])
    plan = llm(body).plan("go home", obs([]))
    assert plan.actions[0].type == "press_key"


def test_gate_rejects_generic_wait_on_empty_unity_screen():
    body = model_body("action_available", [{"type": "wait", "seconds": 1}])
    with pytest.raises(LlmPlannerError, match="grounding gate"):
        llm(body).plan("jump over the obstacle", obs([]))


def test_gate_rejects_invented_tap_on_empty_hierarchy():
    body = model_body("action_available", [{"type": "tap", "x": 540, "y": 1200}])
    with pytest.raises(LlmPlannerError):
        llm(body).plan("jump over the obstacle", obs([]))


def test_gate_allows_grounded_tap():
    body = model_body(
        "action_available",
        [{"type": "tap", "x": 200, "y": 230, "label": "Settings"}],
    )
    plan = llm(body).plan("open settings", obs([SETTINGS]))
    assert plan.actions[0].x == 200
