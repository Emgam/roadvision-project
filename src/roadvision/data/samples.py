"""Annotated sample grids, drawn from the *converted* YOLO dataset.

Reading the written images and label files back (instead of the original XML) makes the
grids a visual check of the whole conversion: a wrong normalisation, a swapped axis or a
bad resize shows up immediately as misplaced boxes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from roadvision.data.convert import DatasetEntry
from roadvision.data.plots import CLASS_COLORS
from roadvision.data.split import stable_key
from roadvision.data.yolo import YoloBox, read_labels
from roadvision.utils.config import DataConfig

TILE = 512
GAP = 8
HEADER = 64
SURFACE = "#fcfcfb"
TILE_BACKGROUND = "#1a1a19"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
COLUMNS = 2


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):  # Pillow without FreeType
        return ImageFont.load_default()


def _rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def _luminance(rgb: tuple[int, int, int]) -> float:
    def channel(c: int) -> float:
        s = c / 255
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_color_on(fill: str) -> str:
    """Black or white, whichever contrasts more with `fill` (WCAG contrast ratio)."""
    lum = _luminance(_rgb(fill))
    return "#000000" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "#ffffff"


def select_samples(
    entries: Sequence[DatasetEntry], per_country: int, seed: int
) -> dict[str, list[DatasetEntry]]:
    """Pick up to `per_country` labelled images per country, covering as many classes as
    possible, in a seeded order that is the same on every machine."""
    chosen: dict[str, list[DatasetEntry]] = {}
    countries = list(dict.fromkeys(e.country for e in entries))
    for country in countries:
        candidates = sorted(
            (e for e in entries if e.country == country and e.n_objects > 0),
            key=lambda e: stable_key(seed, e.stem),
        )
        picked: list[DatasetEntry] = []
        covered: set[int] = set()
        while candidates and len(picked) < per_country:
            best = max(
                candidates,
                key=lambda e: len({k for k, n in enumerate(e.class_counts) if n} - covered),
            )  # max() keeps the first of equal candidates: seeded order breaks ties
            picked.append(best)
            candidates.remove(best)
            covered |= {k for k, n in enumerate(best.class_counts) if n}
        if picked:
            chosen[country] = picked
    return chosen


def draw_annotations(
    image: Image.Image, boxes: Sequence[YoloBox], codes: Mapping[int, str], line_width: int = 2
) -> Image.Image:
    """Draw boxes with a class tag on a copy of `image`."""
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = _font(13)
    for box in boxes:
        color = CLASS_COLORS[box.class_id % len(CLASS_COLORS)]
        x0, y0, x1, y1 = box.to_pixels(*canvas.size)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=line_width)
        text = codes.get(box.class_id, str(box.class_id))
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tag_w, tag_h = right - left + 8, bottom - top + 6
        tag_y = y0 - tag_h if y0 - tag_h >= 0 else y0
        draw.rectangle((x0, tag_y, x0 + tag_w, tag_y + tag_h), fill=color)
        draw.text((x0 + 4 - left, tag_y + 3 - top), text, fill=text_color_on(color), font=font)
    return canvas


def render_grid(
    country: str, samples: Sequence[DatasetEntry], root: Path, config: DataConfig, total: int
) -> Image.Image:
    rows = math.ceil(len(samples) / COLUMNS)
    width = COLUMNS * TILE + (COLUMNS + 1) * GAP
    height = HEADER + rows * TILE + (rows + 1) * GAP
    grid = Image.new("RGB", (width, height), SURFACE)
    draw = ImageDraw.Draw(grid)
    draw.text((GAP, 8), country.replace("_", " "), fill=TEXT, font=_font(20))
    draw.text(
        (GAP, 34),
        f"{len(samples)} of {total:,} images, boxes read back from the YOLO labels",
        fill=TEXT_SECONDARY,
        font=_font(13),
    )
    legend_x = width - GAP
    for spec, color in reversed(list(zip(config.classes, CLASS_COLORS, strict=False))):
        label = f"{spec.code} {spec.display_name}"
        text_w = draw.textlength(label, font=_font(13))
        legend_x -= text_w + 24
        draw.rectangle((legend_x, 38, legend_x + 12, 50), fill=color)
        draw.text((legend_x + 16, 36), label, fill=TEXT, font=_font(13))

    codes = {c.id: c.code for c in config.classes}
    for k, entry in enumerate(samples):
        with Image.open(root / entry.image) as source:
            scale = TILE / max(source.size)
            size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
            tile_image = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        boxes = read_labels(root / entry.label, config.num_classes)
        tile_image = draw_annotations(tile_image, boxes, codes)
        column, row = k % COLUMNS, k // COLUMNS
        x = GAP + column * (TILE + GAP)
        y = HEADER + GAP + row * (TILE + GAP)
        draw.rectangle((x, y, x + TILE - 1, y + TILE - 1), fill=TILE_BACKGROUND)
        grid.paste(tile_image, (x + (TILE - size[0]) // 2, y + (TILE - size[1]) // 2))
    return grid


def make_sample_grids(
    config: DataConfig, root: Path, entries: Sequence[DatasetEntry], out_dir: Path
) -> list[Path]:
    """One JPEG grid per country in `out_dir`; returns their paths."""
    per_country = config.conversion.samples_per_country
    if per_country == 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    totals = {c: sum(e.country == c for e in entries) for c in config.country_names}
    paths = []
    for country, samples in select_samples(entries, per_country, config.split.seed).items():
        grid = render_grid(country, samples, root, config, totals.get(country, 0))
        path = out_dir / f"{country}.jpg"
        grid.save(path, "JPEG", quality=85)
        paths.append(path)
    return paths
