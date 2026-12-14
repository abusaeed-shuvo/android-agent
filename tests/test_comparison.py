import pytest
from PIL import Image

from vision.comparison import ComparisonError, compare_images


def _save(tmp_path, name, size=(10, 10), color=(0, 0, 0)):
    path = tmp_path / name
    Image.new("RGB", size, color).save(path)
    return path


def test_identical_images(tmp_path):
    a = _save(tmp_path, "a.png")
    b = _save(tmp_path, "b.png")
    result = compare_images(a, b)
    assert result.changed is False
    assert result.changed_pixel_percentage == 0.0
    assert result.mean_absolute_difference == 0.0
    assert (result.width, result.height) == (10, 10)
    assert result.compared is True and result.same_dimensions is True


def test_different_images(tmp_path):
    a = _save(tmp_path, "a.png", color=(0, 0, 0))
    b = _save(tmp_path, "b.png", color=(255, 255, 255))
    result = compare_images(a, b)
    assert result.changed is True
    assert result.changed_pixel_percentage == 100.0
    assert result.mean_absolute_difference == 255.0


def test_partial_change_percentage(tmp_path):
    a_path = tmp_path / "a.png"
    b_path = tmp_path / "b.png"
    Image.new("RGB", (10, 10), (0, 0, 0)).save(a_path)
    img = Image.new("RGB", (10, 10), (0, 0, 0))
    for x in range(5):  # half the pixels
        img.putpixel((x, 0), (255, 255, 255))
    img.save(b_path)
    result = compare_images(a_path, b_path, change_threshold_pct=0.1)
    assert result.changed_pixel_percentage == 5.0


def test_different_dimensions_not_compared(tmp_path):
    a = _save(tmp_path, "a.png", size=(10, 10))
    b = _save(tmp_path, "b.png", size=(20, 10))
    result = compare_images(a, b)
    assert result.same_dimensions is False
    assert result.compared is False
    assert (result.width, result.other_width) == (10, 20)


def test_missing_file(tmp_path):
    existing = _save(tmp_path, "a.png")
    with pytest.raises(ComparisonError, match="not found"):
        compare_images(tmp_path / "missing.png", existing)


def test_invalid_image_file(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"this is not an image")
    good = _save(tmp_path, "good.png")
    with pytest.raises(ComparisonError, match="decode"):
        compare_images(good, bad)


def test_threshold_ignores_tiny_noise(tmp_path):
    a = _save(tmp_path, "a.png", color=(100, 100, 100))
    b = _save(tmp_path, "b.png", color=(104, 104, 104))  # diff 4 <= threshold 8
    result = compare_images(a, b, pixel_threshold=8, change_threshold_pct=0.1)
    assert result.changed is False
    assert result.changed_pixel_percentage == 0.0
    assert result.mean_absolute_difference == 4.0


def test_threshold_zero_counts_any_difference(tmp_path):
    a = _save(tmp_path, "a.png", color=(100, 100, 100))
    b = _save(tmp_path, "b.png", color=(101, 100, 100))
    result = compare_images(a, b, pixel_threshold=0, change_threshold_pct=0.1)
    assert result.changed is True


def test_change_threshold_gates_changed_flag(tmp_path):
    a_path = tmp_path / "a.png"
    b_path = tmp_path / "b.png"
    Image.new("RGB", (10, 10), (0, 0, 0)).save(a_path)
    img = Image.new("RGB", (10, 10), (0, 0, 0))
    img.putpixel((0, 0), (255, 255, 255))  # 1% of pixels
    img.save(b_path)
    assert compare_images(a_path, b_path, change_threshold_pct=5.0).changed is False
    assert compare_images(a_path, b_path, change_threshold_pct=0.5).changed is True


def test_invalid_thresholds_rejected(tmp_path):
    a = _save(tmp_path, "a.png")
    with pytest.raises(ValueError):
        compare_images(a, a, pixel_threshold=256)
    with pytest.raises(ValueError):
        compare_images(a, a, change_threshold_pct=101.0)
