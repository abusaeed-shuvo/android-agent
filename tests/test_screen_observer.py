from unittest.mock import MagicMock

import pytest

from device.adb import AdbClient, AdbError
from vision.screen_observer import capture_screen, get_device_info

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-png-data"


def test_capture_screen_writes_png(tmp_path, fake_run):
    fake_run.return_value = MagicMock(returncode=0, stdout=PNG, stderr="")
    out = tmp_path / "shot.png"
    result = capture_screen(out, client=AdbClient(adb_path="adb"))
    assert result == out
    assert out.read_bytes() == PNG
    assert fake_run.call_args[0][0] == ["adb", "exec-out", "screencap", "-p"]


def test_capture_screen_rejects_non_png(tmp_path, fake_run):
    fake_run.return_value = MagicMock(returncode=0, stdout=b"junk", stderr="")
    with pytest.raises(AdbError, match="valid PNG"):
        capture_screen(tmp_path / "shot.png", client=AdbClient(adb_path="adb"))
    assert not (tmp_path / "shot.png").exists()


def test_get_device_info_returns_structured_info(fake_run, monkeypatch, capsys):
    c = AdbClient(adb_path="adb")

    def fake_shell(*args, **kwargs):
        joined = " ".join(args)
        if "ro.product.model" in joined:
            return "Pixel 8\n"
        if "ro.build.version.release" in joined:
            return "15\n"
        if "wm" in joined:
            return "Physical size: 1080x2400\n"
        return ""

    monkeypatch.setattr(c, "shell", fake_shell)
    info = get_device_info(client=c)
    assert info.model == "Pixel 8"
    assert info.android_version == "15"
    assert (info.width, info.height) == (1080, 2400)
    out = capsys.readouterr().out
    assert "model: Pixel 8" in out and "display: 1080x2400" in out
