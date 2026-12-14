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


# --- Phase 2 CLI extensions -------------------------------------------------


def _png_bytes(tmp_path, name="shot.png", color=(10, 20, 30)):
    from PIL import Image

    path = tmp_path / name
    Image.new("RGB", (8, 8), color).save(path)
    return path


def _stub_device_info(monkeypatch):
    """Avoid shell text parsing in observe tests (mock returns bytes)."""
    from device.adb import AdbClient, DeviceInfo

    monkeypatch.setattr(
        AdbClient,
        "get_device_info",
        lambda self: DeviceInfo(
            model="SM-A515F",
            android_version="13",
            width=1080,
            height=2400,
        ),
    )


def test_help_includes_new_options(capsys):
    from vision.screen_observer import build_parser

    help_text = build_parser().format_help()
    for flag in ("--hierarchy", "--ocr", "--json", "--compare", "--output", "--info"):
        assert flag in help_text


def test_compare_mode_is_offline(tmp_path, capsys):
    from vision.screen_observer import main

    a = _png_bytes(tmp_path, "a.png")
    b = _png_bytes(tmp_path, "b.png", color=(200, 200, 200))
    main(["--compare", str(a), str(b)])
    out = capsys.readouterr().out
    assert "changed: True" in out
    assert "visual" in out  # the not-action-success disclaimer


def test_compare_mode_json(tmp_path, capsys):
    import json

    from vision.screen_observer import main

    a = _png_bytes(tmp_path)
    main(["--compare", str(a), str(a), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["changed"] is False
    assert data["changed_pixel_percentage"] == 0.0


def test_observe_without_new_flags_keeps_old_behavior(tmp_path, fake_run, capsys):
    from vision.screen_observer import main

    fake_run.return_value = MagicMock(returncode=0, stdout=PNG, stderr="")
    main(["--output", str(tmp_path / "shot.png")])
    out = capsys.readouterr().out
    assert "Screenshot saved:" in out
    assert (tmp_path / "shot.png").read_bytes() == PNG


def test_observe_json_stdout_is_pure_json(tmp_path, fake_run, monkeypatch, capsys):
    import json

    _stub_device_info(monkeypatch)
    from vision.screen_observer import main

    fake_run.return_value = MagicMock(returncode=0, stdout=PNG, stderr="")
    main(["--output", str(tmp_path / "shot.png"), "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)  # stdout must be valid JSON only
    assert "Screenshot saved" in captured.err
    assert data["screenshot"]["path"].endswith("shot.png")
    assert data["elements"] == [] and data["ocr"] == []


def test_observe_hierarchy_and_ocr_flags(tmp_path, fake_run, monkeypatch, capsys):
    import json

    _stub_device_info(monkeypatch)
    import vision.screen_observer as observer
    from vision.models import Bounds, OcrElement, UiElement

    fake_run.return_value = MagicMock(returncode=0, stdout=PNG, stderr="")
    bounds = Bounds(left=0, top=0, right=100, bottom=40)
    seen = {}

    def fake_hierarchy(client, *, width=None, height=None):
        seen["size"] = (width, height)
        return [UiElement(text="Settings", bounds=bounds)]

    def fake_ocr(path, *, min_confidence=0.0):
        return [OcrElement(text="Battery", confidence=0.8, bounds=bounds)]

    monkeypatch.setattr(observer, "capture_hierarchy", fake_hierarchy)
    monkeypatch.setattr(observer, "run_ocr", fake_ocr)
    observer.main(
        [
            "--output",
            str(tmp_path / "shot.png"),
            "--hierarchy",
            "--ocr",
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert "size" in seen  # hierarchy capture was invoked
    texts = {(e["text"], e["source"]) for e in data["elements"]}
    assert ("Settings", "hierarchy") in texts
    assert ("Battery", "ocr") in texts
    assert data["ocr"][0]["text"] == "Battery"
