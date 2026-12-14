from unittest.mock import MagicMock

import pytest

from control.adb_controller import (
    ADBController,
    Device,
    escape_input_text,
    validate_swipe_duration,
)


@pytest.fixture
def dry():
    return ADBController(dry_run=True, device=Device(width=100, height=200))


def test_dry_run_is_default_and_never_calls_subprocess(fake_run):
    c = ADBController(device=Device(width=100, height=200))
    assert c.dry_run is True
    assert c.tap(10, 20) is None
    assert fake_run.call_count == 0


@pytest.mark.parametrize("x,y", [(99, 199), (0, 0), (50, 100)])
def test_valid_coordinates(dry, x, y):
    assert dry.tap(x, y) is None


@pytest.mark.parametrize("x,y", [(-1, 0), (100, 0), (0, -1), (0, 200), (100, 200)])
def test_invalid_coordinates(dry, x, y):
    with pytest.raises(ValueError):
        dry.tap(x, y)


@pytest.mark.parametrize("x,y", [(1.5, 0), ("10", 0), (True, 0), (0, None)])
def test_non_integer_coordinates(dry, x, y):
    with pytest.raises(TypeError):
        dry.tap(x, y)


def test_command_construction_with_serial(fake_run):
    c = ADBController(dry_run=False, device=Device(width=100, height=200), serial="S1")
    c.tap(1, 2)
    args, kwargs = fake_run.call_args
    assert args[0][1:] == ["-s", "S1", "shell", "input", "tap", "1", "2"]
    assert args[0][0].endswith("adb")
    assert kwargs["shell"] is False if "shell" in kwargs else True  # never shell=True
    assert kwargs.get("timeout") == c.client.timeout


def test_swipe_command_and_default_duration(dry, capsys):
    dry.swipe(1, 2, 3, 4)
    assert "swipe', '1', '2', '3', '4', '300'" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [-1, 60_001])
def test_out_of_range_swipe_duration(dry, bad):
    with pytest.raises(ValueError):
        dry.swipe(0, 0, 1, 1, duration=bad)


@pytest.mark.parametrize("bad", [1.5, "300", True, None])
def test_non_integer_swipe_duration(dry, bad):
    with pytest.raises(TypeError):
        dry.swipe(0, 0, 1, 1, duration=bad)
    with pytest.raises(TypeError):
        validate_swipe_duration(bad)


@pytest.mark.parametrize("ok", [0, 1, 300, 60_000])
def test_valid_swipe_duration(ok):
    assert validate_swipe_duration(ok) == ok


def test_key_allowlist(dry):
    dry.key("HOME")
    with pytest.raises(ValueError):
        dry.key("VOLUME_UP")


def test_text_escaping():
    assert escape_input_text("hello world") == "hello%sworld"
    assert escape_input_text("100% sure") == "100%%%ssure"
    assert escape_input_text('a"b;c') == 'a\\"b\\;c'


def test_text_rejects_newline_and_empty(dry):
    with pytest.raises(ValueError):
        dry.text("line1\nline2")
    with pytest.raises(ValueError):
        dry.text("")


def test_detect_display_size_updates_bounds(fake_run):
    c = ADBController(dry_run=True)
    fake_run.return_value = MagicMock(
        returncode=0, stdout="Physical size: 720x1600\n", stderr=""
    )
    assert c.detect_display_size() == (720, 1600)
    assert (c.device.width, c.device.height) == (720, 1600)
    with pytest.raises(ValueError):
        c.tap(720, 0)


def test_execute_failure_not_retried(fake_run):
    fake_run.return_value = MagicMock(returncode=1, stdout="", stderr="offline")
    c = ADBController(dry_run=False)
    from device.adb import AdbError

    with pytest.raises(AdbError, match="offline"):
        c.tap(1, 1)
    assert fake_run.call_count == 1
