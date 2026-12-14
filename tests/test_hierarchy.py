import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from device.adb import AdbClient
from vision.hierarchy import (
    HierarchyError,
    capture_hierarchy,
    parse_bounds,
    parse_hierarchy_xml,
)

SAMPLE = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout"
        package="com.example.app" content-desc="" clickable="false"
        scrollable="false" focused="false" enabled="true"
        bounds="[0,0][1080,2400]">
    <node index="0" text="Settings" resource-id="com.example.app:id/title"
          class="android.widget.TextView" package="com.example.app"
          content-desc="Settings title" clickable="true" scrollable="false"
          focused="false" enabled="true" bounds="[10,20][210,120]" />
    <node index="1" text="" resource-id="com.example.app:id/icon"
          class="android.widget.ImageView" package="com.example.app"
          content-desc="App icon" clickable="false" scrollable="true"
          focused="true" enabled="false" bounds="[220,140][320,240]" />
  </node>
</hierarchy>"""


def test_parse_valid_xml_nested():
    elements = parse_hierarchy_xml(SAMPLE)
    assert len(elements) == 3
    title = elements[1]
    assert title.text == "Settings"
    assert title.content_description == "Settings title"
    assert title.resource_id == "com.example.app:id/title"
    assert title.class_name == "android.widget.TextView"
    assert title.package_name == "com.example.app"
    assert title.clickable is True
    assert title.scrollable is False
    assert title.enabled is True
    assert title.bounds is not None
    assert (title.bounds.left, title.bounds.top) == (10, 20)
    assert (title.bounds.right, title.bounds.bottom) == (210, 120)
    assert title.bounds.width == 200
    assert title.bounds.height == 100
    assert title.bounds.center_x == 110
    assert title.bounds.center_y == 70


def test_element_without_text_is_kept():
    elements = parse_hierarchy_xml(SAMPLE)
    icon = elements[2]
    assert icon.text == ""
    assert icon.label == "App icon"
    assert icon.scrollable is True and icon.focused is True
    assert icon.enabled is False


def test_empty_hierarchy():
    assert parse_hierarchy_xml('<hierarchy rotation="0" />') == []


def test_missing_attributes_default():
    xml = '<hierarchy><node bounds="[0,0][5,5]" /></hierarchy>'
    (el,) = parse_hierarchy_xml(xml)
    assert el.text == "" and el.class_name == "" and el.package_name == ""
    assert el.clickable is False and el.focused is False
    assert el.source == "hierarchy"


def test_missing_bounds_gives_none_but_keeps_element():
    xml = '<hierarchy><node text="Hi" /></hierarchy>'
    (el,) = parse_hierarchy_xml(xml)
    assert el.text == "Hi"
    assert el.bounds is None
    assert el.within_display is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("[10,20][210,120]", (10, 20, 210, 120)),
        ("", None),
        (None, None),
        ("not-bounds", None),
        ("[10,20]", None),
        ("[210,120][10,20]", None),  # inverted -> invalid
    ],
)
def test_parse_bounds(raw, expected):
    result = parse_bounds(raw)
    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert (result.left, result.top, result.right, result.bottom) == expected


def test_bounds_validated_against_display():
    elements = parse_hierarchy_xml(SAMPLE, width=1080, height=2400)
    assert all(el.within_display is True for el in elements)
    out = parse_hierarchy_xml(
        '<hierarchy><node text="x" bounds="[0,0][2000,3000]" /></hierarchy>',
        width=1080,
        height=2400,
    )
    assert out[0].within_display is False


def test_malformed_xml_raises():
    with pytest.raises(HierarchyError, match="Malformed"):
        parse_hierarchy_xml("<hierarchy><node")
    with pytest.raises(HierarchyError):
        parse_hierarchy_xml("not xml at all")


def _fake_client(monkeypatch, xml_text, pull_side_effect=None):
    """AdbClient whose shell/pull are fakes; records shell calls."""
    client = AdbClient(adb_path="adb")
    calls: list[tuple] = []
    real_pull = client.pull

    def fake_shell(*args, **kwargs):
        calls.append(args)
        return ""

    def fake_pull(remote, local, **kwargs):
        calls.append(("pull", remote, local))
        if pull_side_effect is not None:
            raise pull_side_effect
        Path(local).write_text(xml_text, encoding="utf-8")

    monkeypatch.setattr(client, "shell", fake_shell)
    monkeypatch.setattr(client, "pull", fake_pull)
    return client, calls, real_pull


def test_capture_hierarchy_and_cleanup(monkeypatch, tmp_path):
    client, calls, _ = _fake_client(monkeypatch, SAMPLE)
    elements = capture_hierarchy(client, width=1080, height=2400)
    assert len(elements) == 3
    joined = [" ".join(str(a) for a in c) for c in calls]
    assert any(
        j.startswith("uiautomator dump /data/local/tmp/android-agent-") for j in joined
    )
    assert any(j.startswith("rm -f /data/local/tmp/android-agent-") for j in joined)
    pull_call = next(c for c in calls if c[0] == "pull")
    assert not Path(pull_call[2]).exists()  # local temp deleted


def test_capture_hierarchy_cleans_up_after_parse_error(monkeypatch, tmp_path):
    client, calls, _ = _fake_client(monkeypatch, "<hierarchy><broken")
    with pytest.raises(HierarchyError, match="Malformed"):
        capture_hierarchy(client)
    assert any(c[0] == "rm" for c in calls)  # remote cleanup still attempted
    pull_call = next(c for c in calls if c[0] == "pull")
    assert not Path(pull_call[2]).exists()


def test_capture_hierarchy_cleans_up_after_pull_failure(monkeypatch):
    from device.adb import AdbError

    client, calls, _ = _fake_client(
        monkeypatch, SAMPLE, pull_side_effect=AdbError("pull failed")
    )
    with pytest.raises(HierarchyError, match="Failed to capture"):
        capture_hierarchy(client)
    assert any(c[0] == "rm" for c in calls)


def test_capture_hierarchy_remote_paths_are_unique(monkeypatch):
    client, calls, _ = _fake_client(monkeypatch, SAMPLE)
    capture_hierarchy(client)
    capture_hierarchy(client)
    dumps = [c for c in calls if c[0] == "uiautomator"]
    assert dumps[0][2] != dumps[1][2]


def test_root_is_not_confused_with_node():
    root = ET.fromstring(SAMPLE)
    assert root.tag == "hierarchy"
    assert len(list(root.iter("node"))) == 3


def test_no_shell_true(fake_run):
    client = AdbClient(adb_path="adb")

    real_run = fake_run
    real_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
    client.shell("uiautomator", "dump", "/data/local/tmp/x.xml")
    _, kwargs = real_run.call_args
    assert kwargs.get("shell") is not True
