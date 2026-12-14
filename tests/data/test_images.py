from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from roadvision.data.images import ImageReadError, difference_hash, hamming, inspect_image

from .synthetic import jpeg_bytes


def write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_valid_jpeg(tmp_path: Path) -> None:
    info = inspect_image(write(tmp_path, "a.jpg", jpeg_bytes(640, 480, seed=1)))

    assert (info.width, info.height, info.mode, info.format) == (640, 480, "RGB", "JPEG")
    assert info.jpeg_eoi is True
    assert info.truncated is False
    assert info.exif_orientation == 1 and not info.rotated_by_exif
    assert len(info.md5) == 32 and len(info.dhash) == 16


def test_missing_end_marker_is_decoded_but_flagged(tmp_path: Path) -> None:
    info = inspect_image(write(tmp_path, "a.jpg", jpeg_bytes(64, 64, seed=1)[:-2]))
    assert info.truncated is True
    assert info.jpeg_eoi is False


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "empty file"),
        (b"not an image at all", "not a recognised image format"),
        (jpeg_bytes(64, 64, seed=1)[:200], "Truncated|truncated|broken"),
    ],
    ids=["empty", "garbage", "header-only"],
)
def test_unreadable_files_raise(tmp_path: Path, data: bytes, message: str) -> None:
    with pytest.raises(ImageReadError, match=message):
        inspect_image(write(tmp_path, "a.jpg", data))


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ImageReadError, match="unreadable"):
        inspect_image(tmp_path / "missing.jpg")


def test_exif_orientation_and_grayscale(tmp_path: Path) -> None:
    info = inspect_image(write(tmp_path, "a.jpg", jpeg_bytes(64, 48, seed=2, mode="L", exif=True)))
    assert info.mode == "L"
    assert info.exif_orientation == 6 and info.rotated_by_exif


def test_png_has_no_jpeg_marker_check(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buffer, "PNG")
    info = inspect_image(write(tmp_path, "a.png", buffer.getvalue()))
    assert info.format == "PNG" and info.jpeg_eoi is None


def test_dhash_is_stable_under_resize_and_recompression() -> None:
    original = Image.open(io.BytesIO(jpeg_bytes(1200, 800, seed=5)))
    smaller = original.resize((600, 400))
    buffer = io.BytesIO()
    smaller.save(buffer, "JPEG", quality=60)
    recompressed = Image.open(buffer)

    assert hamming(difference_hash(original), difference_hash(recompressed)) <= 4


def test_dhash_separates_different_images() -> None:
    a = Image.open(io.BytesIO(jpeg_bytes(600, 600, seed=1)))
    b = Image.open(io.BytesIO(jpeg_bytes(600, 600, seed=2)))
    assert hamming(difference_hash(a), difference_hash(b)) > 10


def test_identical_bytes_share_md5(tmp_path: Path) -> None:
    data = jpeg_bytes(64, 64, seed=3)
    first = inspect_image(write(tmp_path, "a.jpg", data))
    second = inspect_image(write(tmp_path, "b.jpg", data))
    assert first.md5 == second.md5


def test_garbage_is_still_unreadable_when_ultralytics_wraps_pil(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Importing Ultralytics swaps PIL.Image.open for a wrapper that imports pi-heif on
    unknown files; offline and without pi-heif that import fails."""

    def ultralytics_like_open(*args: object, **kwargs: object) -> Image.Image:
        raise ModuleNotFoundError("No module named 'pi_heif'")

    monkeypatch.setattr(Image, "open", ultralytics_like_open)
    path = tmp_path / "garbage.jpg"
    path.write_bytes(b"not an image at all")
    with pytest.raises(ImageReadError, match="not a recognised image format"):
        inspect_image(path)
