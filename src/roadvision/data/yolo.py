"""YOLO label format: conversion from Pascal VOC boxes, reading and writing.

A YOLO label line is ``<class> <x_center> <y_center> <width> <height>``, every coordinate
normalised by the image size to [0, 1].

RDD2022 VOC coordinates are continuous pixel edges in [0, W] x [0, H]: boxes start at
x = 0 and end at x = W, and many coordinates are non-integer (see reports/data). They are
therefore normalised directly, without the +/-1 shift of 1-based inclusive VOC pixels.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from roadvision.utils.paths import write_text_lf

DECIMALS = 6


@dataclass(frozen=True, slots=True)
class YoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_line(self) -> str:
        values = (self.x_center, self.y_center, self.width, self.height)
        return f"{self.class_id} " + " ".join(f"{v:.{DECIMALS}f}" for v in values)

    def to_pixels(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        """``(x0, y0, x1, y1)`` in pixels of an image of the given size."""
        half_w, half_h = self.width / 2, self.height / 2
        return (
            (self.x_center - half_w) * image_width,
            (self.y_center - half_h) * image_height,
            (self.x_center + half_w) * image_width,
            (self.y_center + half_h) * image_height,
        )


def voc_to_yolo(
    class_id: int,
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[YoloBox | None, bool]:
    """Clip a VOC box ``(xmin, ymin, xmax, ymax)`` to the image and normalise it.

    Returns ``(box, clipped)``. ``box`` is None when nothing of the box lies inside the
    image; ``clipped`` tells whether the box had to be cut at the image border.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"invalid image size {image_width}x{image_height}")
    xmin, ymin, xmax, ymax = box
    x0, x1 = min(max(xmin, 0.0), image_width), min(max(xmax, 0.0), image_width)
    y0, y1 = min(max(ymin, 0.0), image_height), min(max(ymax, 0.0), image_height)
    clipped = (x0, y0, x1, y1) != (xmin, ymin, xmax, ymax)
    if x1 <= x0 or y1 <= y0:
        return None, clipped
    yolo = YoloBox(
        class_id=class_id,
        x_center=(x0 + x1) / 2 / image_width,
        y_center=(y0 + y1) / 2 / image_height,
        width=(x1 - x0) / image_width,
        height=(y1 - y0) / image_height,
    )
    return yolo, clipped


def parse_line(line: str, num_classes: int | None = None) -> YoloBox:
    """Parse and check one label line. Raises ValueError on anything malformed."""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 values, got {len(parts)}: {line!r}")
    try:
        class_id = int(parts[0])
        x, y, w, h = (float(v) for v in parts[1:])
    except ValueError as exc:
        raise ValueError(f"non-numeric value in {line!r}") from exc
    if class_id < 0 or (num_classes is not None and class_id >= num_classes):
        raise ValueError(f"class {class_id} out of range in {line!r}")
    if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError(f"coordinates must be normalised to (0, 1]: {line!r}")
    return YoloBox(class_id, x, y, w, h)


def read_labels(path: Path, num_classes: int | None = None) -> list[YoloBox]:
    text = path.read_text(encoding="utf-8")
    return [parse_line(line, num_classes) for line in text.splitlines() if line.strip()]


def write_labels(path: Path, boxes: Iterable[YoloBox]) -> None:
    """One line per box; an empty file marks an image without objects (background)."""
    lines = [box.to_line() for box in boxes]
    write_text_lf(path, "".join(f"{line}\n" for line in lines))
