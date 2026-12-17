import numpy as np
import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from recsys.embeddings import load_rgb  # noqa: E402

ORIENTATION = 0x0112


def _red_top(width=20, height=40) -> Image.Image:
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[: height // 2] = (255, 0, 0)
    return Image.fromarray(pixels)


def test_exif_orientation_is_applied(tmp_path):
    upright = _red_top()
    exif = Image.Exif()
    exif[ORIENTATION] = 6  # viewer must rotate 90 degrees clockwise
    path = tmp_path / "phone.png"
    upright.rotate(90, expand=True).save(path, exif=exif)

    assert Image.open(path).size == (40, 20)
    loaded = load_rgb(path)
    assert loaded.size == (20, 40)
    np.testing.assert_array_equal(np.asarray(loaded), np.asarray(upright))


def test_image_without_exif_is_unchanged(tmp_path):
    path = tmp_path / "plain.png"
    _red_top().save(path)
    np.testing.assert_array_equal(np.asarray(load_rgb(path)), np.asarray(_red_top()))


def test_transparent_image_becomes_rgb(tmp_path):
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (4, 4), (10, 20, 30, 128)).save(path)
    assert load_rgb(path).mode == "RGB"


def test_oversized_image_raises_value_error(tmp_path, monkeypatch):
    path = tmp_path / "big.png"
    _red_top().save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ValueError, match="too many pixels"):
        load_rgb(path)


def test_corrupt_file_raises_os_error(tmp_path):
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(OSError):
        load_rgb(path)
