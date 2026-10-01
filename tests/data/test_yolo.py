"""Bounding-box normalisation and the YOLO label format."""

from __future__ import annotations

from pathlib import Path

import pytest

from roadvision.data.yolo import YoloBox, parse_line, read_labels, voc_to_yolo, write_labels


def test_normalisation_uses_continuous_pixel_edges() -> None:
    box, clipped = voc_to_yolo(3, (100.0, 50.0, 300.0, 150.0), 600, 400)
    assert not clipped
    assert box == YoloBox(3, 200 / 600, 100 / 400, 200 / 600, 100 / 400)


def test_full_image_box_is_exactly_one() -> None:
    box, _ = voc_to_yolo(0, (0.0, 0.0, 4040.0, 2035.0), 4040, 2035)
    assert box is not None and box.to_line() == "0 0.500000 0.500000 1.000000 1.000000"


def test_non_square_images_normalise_each_axis_separately() -> None:
    box, _ = voc_to_yolo(1, (0.0, 1017.5, 404.0, 2035.0), 4040, 2035)
    assert box is not None
    assert box.x_center == pytest.approx(0.05) and box.width == pytest.approx(0.1)
    assert box.y_center == pytest.approx(0.75) and box.height == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((-20.0, 10.0, 100.0, 60.0), (0.0, 10.0, 100.0, 60.0)),
        ((500.0, 350.0, 650.0, 450.0), (500.0, 350.0, 600.0, 400.0)),
    ],
    ids=["left-edge", "bottom-right-corner"],
)
def test_boxes_are_clipped_to_the_image(
    box: tuple[float, float, float, float], expected: tuple[float, float, float, float]
) -> None:
    yolo, clipped = voc_to_yolo(0, box, 600, 400)
    reference, _ = voc_to_yolo(0, expected, 600, 400)
    assert clipped and yolo == reference


@pytest.mark.parametrize(
    "box",
    [(700.0, 10.0, 800.0, 50.0), (10.0, 10.0, 10.0, 50.0), (10.0, 60.0, 50.0, 20.0)],
    ids=["outside", "zero-width", "inverted"],
)
def test_nothing_left_after_clipping_gives_none(box: tuple[float, float, float, float]) -> None:
    assert voc_to_yolo(0, box, 600, 400)[0] is None


def test_invalid_image_size_raises() -> None:
    with pytest.raises(ValueError, match="invalid image size"):
        voc_to_yolo(0, (0.0, 0.0, 1.0, 1.0), 0, 400)


def test_line_format_and_round_trip() -> None:
    box, _ = voc_to_yolo(2, (10.0, 10.0, 16.0, 200.0), 512, 512)
    assert box is not None
    line = box.to_line()
    assert line == "2 0.025391 0.205078 0.011719 0.371094"
    parsed = parse_line(line, num_classes=4)
    assert parsed.class_id == 2
    back = parsed.to_pixels(512, 512)
    assert back == pytest.approx((10.0, 10.0, 16.0, 200.0), abs=1e-3)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("0 0.5 0.5 0.1", "expected 5 values"),
        ("x 0.5 0.5 0.1 0.1", "non-numeric"),
        ("4 0.5 0.5 0.1 0.1", "out of range"),
        ("-1 0.5 0.5 0.1 0.1", "out of range"),
        ("0 1.2 0.5 0.1 0.1", "normalised"),
        ("0 0.5 0.5 0.0 0.1", "normalised"),
    ],
)
def test_malformed_lines_are_rejected(line: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_line(line, num_classes=4)


def test_write_and_read_labels(tmp_path: Path) -> None:
    boxes = [YoloBox(0, 0.5, 0.5, 0.2, 0.3), YoloBox(3, 0.1, 0.9, 0.05, 0.05)]
    path = tmp_path / "labels" / "a.txt"
    write_labels(path, boxes)
    assert (
        path.read_bytes()
        == b"0 0.500000 0.500000 0.200000 0.300000\n3 0.100000 0.900000 0.050000 0.050000\n"
    )
    assert read_labels(path, num_classes=4) == boxes


def test_background_image_gets_an_empty_label_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    write_labels(path, [])
    assert path.read_bytes() == b""
    assert read_labels(path) == []
