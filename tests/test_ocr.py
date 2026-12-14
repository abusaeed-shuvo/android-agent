import subprocess
from unittest.mock import MagicMock

import pytest
from PIL import Image

import vision.ocr as ocr_module
from vision.ocr import (
    OcrError,
    TesseractNotInstalledError,
    find_tesseract,
    run_ocr,
)

HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
    "left\ttop\twidth\theight\tconf\ttext"
)
ROW_PAGE = "1\t1\t0\t0\t0\t0\t0\t0\t100\t100\t-1\t"
ROW_WORD = "5\t1\t1\t1\t1\t1\t10\t20\t90\t30\t87.5\tHello"
ROW_WORD2 = "5\t1\t1\t1\t1\t2\t110\t20\t50\t30\t40.0\tworld"
ROW_LOW = "5\t1\t1\t1\t2\t1\t10\t60\t60\t30\t10.0\tnoise"


def _tsv(*rows):
    return "\n".join([HEADER, ROW_PAGE, *rows]) + "\n"


def _image(tmp_path):
    path = tmp_path / "shot.png"
    Image.new("RGB", (200, 100), (255, 255, 255)).save(path)
    return path


def _mock_run(monkeypatch, stdout="", returncode=0, side_effect=None):
    mock = MagicMock()
    mock.return_value = MagicMock(returncode=returncode, stdout=stdout, stderr="")
    if side_effect is not None:
        mock.side_effect = side_effect
    monkeypatch.setattr(ocr_module.subprocess, "run", mock, raising=False)
    return mock


def test_missing_tesseract_clear_error(tmp_path, monkeypatch):
    img = _image(tmp_path)
    monkeypatch.setattr(ocr_module.shutil, "which", lambda _: None)
    with pytest.raises(TesseractNotInstalledError, match="apt install tesseract-ocr"):
        run_ocr(img)


def test_find_tesseract_none(monkeypatch):
    monkeypatch.setattr(ocr_module.shutil, "which", lambda _: None)
    assert find_tesseract() is None


def test_parse_words_bounds_and_confidence(tmp_path, monkeypatch):
    img = _image(tmp_path)
    _mock_run(monkeypatch, stdout=_tsv(ROW_WORD, ROW_WORD2))
    results = run_ocr(img, tesseract_path="/usr/bin/tesseract")
    assert [r.text for r in results] == ["Hello", "world"]
    hello = results[0]
    assert hello.confidence == pytest.approx(0.875)
    assert hello.bounds is not None
    assert (hello.bounds.left, hello.bounds.top) == (10, 20)
    assert (hello.bounds.right, hello.bounds.bottom) == (100, 50)
    assert (hello.center_x, hello.center_y) == (55, 35)
    assert hello.source == "ocr"


def test_confidence_filtering(tmp_path, monkeypatch):
    img = _image(tmp_path)
    _mock_run(monkeypatch, stdout=_tsv(ROW_WORD, ROW_WORD2, ROW_LOW))
    results = run_ocr(img, min_confidence=0.5, tesseract_path="tesseract")
    assert [r.text for r in results] == ["Hello"]


def test_no_text_returns_empty(tmp_path, monkeypatch):
    img = _image(tmp_path)
    _mock_run(monkeypatch, stdout=_tsv())
    assert run_ocr(img, tesseract_path="tesseract") == []


def test_empty_screenshot_blank_image(tmp_path, monkeypatch):
    img = _image(tmp_path)  # blank white image by construction
    _mock_run(monkeypatch, stdout=_tsv())
    assert run_ocr(img, tesseract_path="tesseract") == []


def test_missing_image_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr_module.shutil, "which", lambda _: "/usr/bin/tesseract")
    with pytest.raises(OcrError, match="not found"):
        run_ocr(tmp_path / "nope.png")


def test_subprocess_timeout(tmp_path, monkeypatch):
    img = _image(tmp_path)
    _mock_run(
        monkeypatch,
        side_effect=subprocess.TimeoutExpired(cmd="tesseract", timeout=1),
    )
    with pytest.raises(OcrError, match="timed out"):
        run_ocr(img, timeout=1, tesseract_path="tesseract")


def test_subprocess_failure(tmp_path, monkeypatch):
    img = _image(tmp_path)
    _mock_run(monkeypatch, stdout="", returncode=1)
    with pytest.raises(OcrError, match="exit 1"):
        run_ocr(img, tesseract_path="tesseract")


def test_command_is_arg_list_without_shell(tmp_path, monkeypatch):
    img = _image(tmp_path)
    mock = _mock_run(monkeypatch, stdout=_tsv(ROW_WORD))
    run_ocr(img, tesseract_path="/usr/bin/tesseract")
    args, kwargs = mock.call_args
    assert args[0][0] == "/usr/bin/tesseract"
    assert args[0][1] == str(img)
    assert "tsv" in args[0]
    assert kwargs.get("shell") is not True
    assert kwargs.get("timeout") == 30.0


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_invalid_min_confidence(tmp_path, bad):
    with pytest.raises(ValueError):
        run_ocr(_image(tmp_path), min_confidence=bad, tesseract_path="tesseract")
