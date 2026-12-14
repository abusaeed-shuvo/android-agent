import subprocess
from unittest.mock import MagicMock

import pytest

from device.adb import (
    AdbClient,
    AdbError,
    parse_devices,
    parse_display_size,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-png-data"


def test_parse_display_size_physical():
    assert parse_display_size("Physical size: 1080x2400\n") == (1080, 2400)


def test_parse_display_size_prefers_override():
    out = "Physical size: 1080x2400\nOverride size: 720x1600\n"
    assert parse_display_size(out) == (720, 1600)


@pytest.mark.parametrize("bad", ["", "no size here", "Physical size: abxcd", "0x0"])
def test_parse_display_size_malformed(bad):
    with pytest.raises(AdbError):
        parse_display_size(bad)


def test_parse_devices():
    out = "List of devices attached\nemulator-5554\tdevice\nabc\toffline\n\n"
    assert parse_devices(out) == {"emulator-5554": "device", "abc": "offline"}


def test_shell_command_without_serial(client):
    assert client.shell_command("wm", "size") == ["adb", "shell", "wm", "size"]


def test_shell_command_with_serial():
    c = AdbClient(serial="PIXEL123", adb_path="adb")
    assert c.shell_command("wm", "size") == [
        "adb",
        "-s",
        "PIXEL123",
        "shell",
        "wm",
        "size",
    ]
    assert c.exec_out_command("screencap", "-p") == [
        "adb",
        "-s",
        "PIXEL123",
        "exec-out",
        "screencap",
        "-p",
    ]


def test_invalid_timeout_rejected():
    with pytest.raises(ValueError):
        AdbClient(timeout=0)


def test_adb_missing_raises_clear_error(fake_run):
    fake_run.side_effect = FileNotFoundError
    with pytest.raises(AdbError, match="not found"):
        AdbClient(adb_path="adb").shell("wm", "size")


def test_timeout_raises_clear_error(fake_run):
    fake_run.side_effect = subprocess.TimeoutExpired(cmd="adb", timeout=5)
    with pytest.raises(AdbError, match="timed out"):
        AdbClient(adb_path="adb", timeout=5).shell("wm", "size")
    assert fake_run.call_count == 1  # never silently retried


def test_nonzero_exit_includes_stderr(fake_run):
    fake_run.return_value = MagicMock(returncode=1, stdout="", stderr="device offline")
    with pytest.raises(AdbError, match="device offline"):
        AdbClient(adb_path="adb").shell("wm", "size")


def test_ensure_device_available(fake_run, monkeypatch):
    c = AdbClient(adb_path="adb")
    monkeypatch.setattr(c, "is_adb_available", lambda: True)
    fake_run.return_value = MagicMock(
        returncode=0, stdout="List of devices attached\nserial1\tdevice\n", stderr=""
    )
    assert c.ensure_device_available() == "serial1"


def test_ensure_device_available_none_ready(fake_run, monkeypatch):
    c = AdbClient(adb_path="adb")
    monkeypatch.setattr(c, "is_adb_available", lambda: True)
    fake_run.return_value = MagicMock(
        returncode=0,
        stdout="List of devices attached\nserial1\tunauthorized\n",
        stderr="",
    )
    with pytest.raises(AdbError, match="unauthorized|No ready"):
        c.ensure_device_available()


def test_get_device_info_tolerates_failures(fake_run, monkeypatch):
    c = AdbClient(adb_path="adb")
    monkeypatch.setattr(c, "shell", MagicMock(side_effect=AdbError("boom")))
    info = c.get_device_info()
    assert info.model is None and info.width is None and not info.has_display_size


def test_screenshot_png_validation(fake_run):
    fake_run.return_value = MagicMock(returncode=0, stdout=PNG, stderr="")
    assert AdbClient(adb_path="adb").capture_screenshot_png() == PNG
    fake_run.return_value = MagicMock(returncode=0, stdout=b"not a png", stderr="")
    with pytest.raises(AdbError, match="valid PNG"):
        AdbClient(adb_path="adb").capture_screenshot_png()
