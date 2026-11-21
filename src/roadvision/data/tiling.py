"""Training-time tiling of high-resolution images (``tile`` stage, experiment E4).

Why: YOLO resizes a whole image so that its long side equals ``imgsz``. Norway's images
are 3643-4040 px wide, so at imgsz 640 a crack is shrunk 6x and 23.5% of Norway's boxes end
up thinner than 8 px (``reports/data``). Cutting the image into overlapping tiles that the
network sees at (almost) full tile resolution keeps those boxes large enough to learn.

How (every value comes from ``tiling`` in ``configs/data.yaml``):

1. **Split first.** Images keep the split and the leakage group the ``convert`` stage gave
   them; every tile inherits both, so tiles of one image never reach two splits.
2. **Which images.** An image is resized by ``source_scale`` (from the RAW original: the
   converted copy is already downscaled), then tiled if it needs more than one window;
   optionally only if it holds a box below ``small_box_px`` at ``reference_imgsz``. Every
   other image is used whole, from the converted dataset (nothing is duplicated here).
3. **Windows.** Along each axis: one window if the side is at most
   ``tile_size * (1 + size_tolerance)``, otherwise ``n = ceil((L - T) / (T * (1 - overlap))) + 1``
   evenly spaced windows of ``tile_size``, the first flush with 0 and the last flush with
   the border, so neighbours overlap by at least ``overlap``.
4. **Boxes.** A box fully inside a tile is copied (renormalised). A box cut by the tile
   edge is clipped and kept when at least ``min_area_ratio`` of its area is inside and the
   visible part is at least ``min_box_px`` thick; otherwise it is dropped *from that tile*
   and counted. Every original box is accounted for: complete in at least one tile, kept
   only as cut parts, or lost (never kept); class ids are never changed.
5. **Empty tiles.** In the training split, tiles without any box are kept with
   probability ``empty_tile_fraction`` (seeded, deterministic); an empty tile that contains
   a dropped cut box is never kept (it would teach "this crack is background").
   Validation and test keep every tile, because they are also used for sliced inference.

Outputs (``tiling.output_dir``, tracked by DVC, never in Git): ``images/<split>``,
``labels/<split>``, ``manifest.csv`` (one row per tile, with its source image and window),
``sources.csv`` (one row per converted image: tiled or not, why, and what happened to each
of its boxes), ``dataset.yaml`` (tiles only; training combines them with the whole
images, see :func:`roadvision.training.dataset.make_tiled_dataset`) and ``summary.json``.
The committed report (``tiling.report_dir``) compares box sizes at whole-image 640 and 960
with the tiled input.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import multiprocessing
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from roadvision.data.analysis import (
    LabelledImage,
    box_pixels,
    composition,
    letterbox_scale,
    read_dataset,
    size_profile,
    whole_image_scale,
)
from roadvision.data.split import SPLITS, stable_key
from roadvision.data.subset import SubsetError, original_paths
from roadvision.data.yolo import YoloBox
from roadvision.utils.config import DataConfig, TilingConfig
from roadvision.utils.log import get_logger
from roadvision.utils.paths import remove_tree, write_text_lf

logger = get_logger(__name__)

SEPARATOR = "__"
MANIFEST_COLUMNS = (
    "split", "country", "stem", "image", "label", "group", "width", "height",
    "stored_width", "stored_height", "resized", "n_objects",
    "source_stem", "scale", "x0", "y0", "x1", "y1", "boxes_whole", "boxes_cut",
    "boxes_dropped",
)  # fmt: skip
SOURCE_COLUMNS = (
    "stem", "split", "country", "group", "width", "height", "tiled", "reason", "scale",
    "scaled_width", "scaled_height", "windows", "tiles_kept", "empty_tiles_dropped",
    "boxes", "boxes_complete", "boxes_cut_only", "boxes_lost",
)  # fmt: skip


class TilingError(RuntimeError):
    """The tiled dataset cannot be built from the inputs."""


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True, slots=True)
class Window:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def tile_id(self, stem: str) -> str:
        return f"{stem}{SEPARATOR}x{self.x0:05d}_y{self.y0:05d}"


def axis_windows(length: int, tile: int, overlap: float, tolerance: float) -> list[tuple[int, int]]:
    """``(start, end)`` of the windows covering ``[0, length)`` along one axis."""
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if length <= tile * (1 + tolerance):
        return [(0, length)]
    stride = tile * (1 - overlap)
    n = math.ceil((length - tile) / stride) + 1
    starts = [round(i * (length - tile) / (n - 1)) for i in range(n)]
    return [(s, s + tile) for s in starts]


def image_windows(width: int, height: int, config: TilingConfig) -> list[Window]:
    xs = axis_windows(width, config.tile_size, config.overlap, config.size_tolerance)
    ys = axis_windows(height, config.tile_size, config.overlap, config.size_tolerance)
    return [Window(x0, y0, x1, y1) for y0, y1 in ys for x0, x1 in xs]


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return max(1, round(width * scale)), max(1, round(height * scale))


@dataclass(frozen=True, slots=True)
class Cut:
    """What one tile does with one box."""

    box: YoloBox | None  # renormalised to the tile; None when dropped
    whole: bool  # the box lies entirely inside the tile
    dropped: bool  # it intersects the tile but too little of it is inside


def cut_box(
    class_id: int,
    pixels: tuple[float, float, float, float],
    window: Window,
    min_area_ratio: float,
    min_box_px: float,
) -> Cut | None:
    """Clip a box (``x0, y0, x1, y1`` in scaled-image pixels) to `window`.

    None when the box does not intersect the window at all.
    """
    bx0, by0, bx1, by1 = pixels
    ix0, iy0 = max(bx0, window.x0), max(by0, window.y0)
    ix1, iy1 = min(bx1, window.x1), min(by1, window.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    area = (bx1 - bx0) * (by1 - by0)
    visible = (ix1 - ix0) * (iy1 - iy0)
    whole = visible >= area * (1 - 1e-9)
    if not whole and (visible < min_area_ratio * area or min(ix1 - ix0, iy1 - iy0) < min_box_px):
        return Cut(None, False, True)
    tw, th = window.width, window.height
    box = YoloBox(
        class_id=class_id,
        x_center=((ix0 + ix1) / 2 - window.x0) / tw,
        y_center=((iy0 + iy1) / 2 - window.y0) / th,
        width=(ix1 - ix0) / tw,
        height=(iy1 - iy0) / th,
    )
    return Cut(box, whole, False)


# --------------------------------------------------------------------------- planning
@dataclass
class TilePlan:
    window: Window
    boxes: list[YoloBox] = field(default_factory=list)
    whole: int = 0
    cut: int = 0
    dropped: int = 0
    keep: bool = True


@dataclass
class ImagePlan:
    image: LabelledImage
    tiled: bool
    reason: str
    scale: float
    scaled: tuple[int, int]
    tiles: list[TilePlan] = field(default_factory=list)
    complete: int = 0
    cut_only: int = 0
    lost: list[int] = field(default_factory=list)  # class id of each lost box
    empty_dropped: int = 0

    @property
    def kept_tiles(self) -> list[TilePlan]:
        return [t for t in self.tiles if t.keep]


def has_small_box(image: LabelledImage, config: TilingConfig) -> bool:
    scale = letterbox_scale(image.width, image.height, config.reference_imgsz)
    return any(min(box_pixels(image, b, scale)) < config.small_box_px for b in image.boxes)


def keep_empty(tile_id: str, config: TilingConfig) -> bool:
    """Seeded, platform-independent coin flip with probability ``empty_tile_fraction``."""
    draw = int(stable_key(config.seed, tile_id)[:12], 16) / 16**12
    return draw < config.empty_tile_fraction


def plan_image(image: LabelledImage, config: TilingConfig) -> ImagePlan:
    """Decide whether `image` is tiled and what every tile contains (no file access)."""
    scaled = scaled_size(image.width, image.height, config.source_scale)
    windows = image_windows(*scaled, config)
    plan = ImagePlan(image, False, "tiled", config.source_scale, scaled)
    if len(windows) == 1:
        plan.reason = "fits_one_window"
        return plan
    if config.require_small_boxes and not has_small_box(image, config):
        plan.reason = "no_small_box"
        return plan
    plan.tiled = True
    plan.tiles = [TilePlan(w) for w in windows]
    sw, sh = scaled
    for box in image.boxes:
        pixels = (
            (box.cx - box.w / 2) * sw,
            (box.cy - box.h / 2) * sh,
            (box.cx + box.w / 2) * sw,
            (box.cy + box.h / 2) * sh,
        )
        kept_whole = kept_cut = False
        for tile in plan.tiles:
            cut = cut_box(box.class_id, pixels, tile.window, config.min_area_ratio, config.min_box_px)  # fmt: skip
            if cut is None:
                continue
            if cut.dropped:
                tile.dropped += 1
                continue
            assert cut.box is not None
            tile.boxes.append(cut.box)
            if cut.whole:
                tile.whole += 1
                kept_whole = True
            else:
                tile.cut += 1
                kept_cut = True
        if kept_whole:
            plan.complete += 1
        elif kept_cut:
            plan.cut_only += 1
        else:
            plan.lost.append(box.class_id)
    if image.split == "train":
        for tile in plan.tiles:
            if not tile.boxes:
                tile.keep = not tile.dropped and keep_empty(tile.window.tile_id(image.stem), config)
                plan.empty_dropped += not tile.keep
    return plan


# --------------------------------------------------------------------------- writing
@dataclass(frozen=True)
class TileTask:
    source: Path
    expected_size: tuple[int, int]
    scaled: tuple[int, int]
    crops: tuple[tuple[tuple[int, int, int, int], Path], ...]
    jpeg_quality: int


def write_tiles(task: TileTask) -> int:
    """Resize one original once and save its kept tiles. Returns the number written."""
    with Image.open(task.source) as image:
        if image.size != task.expected_size:
            raise TilingError(
                f"{task.source} is {image.size[0]}x{image.size[1]}, the dataset says "
                f"{task.expected_size[0]}x{task.expected_size[1]}"
            )
        if task.scaled != image.size:
            image.draft("RGB", task.scaled)  # JPEG: decode at a reduced scale (faster)
            scaled = image.convert("RGB").resize(task.scaled, Image.Resampling.LANCZOS)
        else:
            scaled = image.convert("RGB")
    for box, target in task.crops:
        target.parent.mkdir(parents=True, exist_ok=True)
        scaled.crop(box).save(target, "JPEG", quality=task.jpeg_quality)
    return len(task.crops)


def _parallel(tasks: Sequence[TileTask], workers: int) -> Iterable[int]:
    if workers <= 1 or len(tasks) < 2:
        yield from map(write_tiles, tasks)
        return
    context = multiprocessing.get_context("spawn")  # same behaviour on Windows and Linux
    chunksize = max(1, min(16, len(tasks) // (workers * 8)))
    with ProcessPoolExecutor(max_workers=min(workers, 61), mp_context=context) as executor:
        yield from executor.map(write_tiles, tasks, chunksize=chunksize)


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _csv(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def manifest_rows(plans: Sequence[ImagePlan]) -> list[list[object]]:
    rows: list[list[object]] = []
    for plan in plans:
        image = plan.image
        for tile in plan.kept_tiles:
            tile_id = tile.window.tile_id(image.stem)
            w = tile.window
            rows.append(
                [image.split, image.country, tile_id, f"images/{image.split}/{tile_id}.jpg",
                 f"labels/{image.split}/{tile_id}.txt", image.group, w.width, w.height,
                 w.width, w.height, _bool(plan.scale != 1), len(tile.boxes), image.stem,
                 plan.scale, w.x0, w.y0, w.x1, w.y1, tile.whole, tile.cut, tile.dropped]
            )  # fmt: skip
    return rows


def source_rows(plans: Sequence[ImagePlan]) -> list[list[object]]:
    return [
        [p.image.stem, p.image.split, p.image.country, p.image.group, p.image.width,
         p.image.height, _bool(p.tiled), p.reason, p.scale, p.scaled[0], p.scaled[1],
         len(p.tiles), len(p.kept_tiles), p.empty_dropped, len(p.image.boxes), p.complete,
         p.cut_only, len(p.lost)]
        for p in plans
    ]  # fmt: skip


def settings_record(tiling: TilingConfig) -> dict[str, Any]:
    """The tiling settings as written to reports: no machine-specific absolute paths.

    The configured folders are absolute once the config is bound to a project root, so
    only the dataset folder's name is recorded; the report is identical on every machine.
    """
    record = tiling.model_dump(mode="json", exclude={"output_dir", "report_dir"})
    record["output_dataset"] = Path(tiling.output_dir).name
    return record


def tiled_scale(plan: ImagePlan, tile_size: int) -> float:
    """Factor from the original image to what the network sees when training on tiles."""
    if not plan.tiled:
        return letterbox_scale(plan.image.width, plan.image.height, tile_size)
    window = plan.tiles[0].window  # all windows of an image have the same size
    return plan.scale * tile_size / max(window.width, window.height)


def box_size_comparison(
    plans: Sequence[ImagePlan], config: TilingConfig, class_names: dict[int, str], small_px: float
) -> dict[str, Any]:
    """Box sizes the network sees: whole image at each ``compare_imgsz`` vs tiled input."""
    images = [p.image for p in plans]
    scales = {p.image.stem: tiled_scale(p, config.tile_size) for p in plans}
    result = {
        f"whole_{size}": size_profile(images, whole_image_scale(size), class_names, small_px)
        for size in config.compare_imgsz
    }
    result[f"tiled_{config.tile_size}"] = size_profile(
        images, lambda image: scales[image.stem], class_names, small_px
    )
    return result


def summarize(plans: Sequence[ImagePlan], config: DataConfig) -> dict[str, Any]:
    tiling = config.tiling
    assert tiling is not None
    names = config.class_names
    per_split: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    per_country: dict[str, Counter[str]] = defaultdict(Counter)
    lost_by_class: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for plan in plans:
        split, country = per_split[plan.image.split], per_country[plan.image.country]
        reasons[plan.reason if not plan.tiled else "tiled"] += 1
        country["images"] += 1
        if not plan.tiled:
            split["whole_images"] += 1
            continue
        kept = plan.kept_tiles
        for counter in (split, country):
            counter["tiled_images"] += 1
            counter["windows"] += len(plan.tiles)
            counter["tiles_kept"] += len(kept)
            counter["empty_tiles_kept"] += sum(not t.boxes for t in kept)
            counter["empty_tiles_dropped"] += plan.empty_dropped
            counter["boxes"] += len(plan.image.boxes)
            counter["boxes_complete"] += plan.complete
            counter["boxes_cut_only"] += plan.cut_only
            counter["boxes_lost"] += len(plan.lost)
            counter["cut_boxes_kept"] += sum(t.cut for t in kept)
            counter["cut_boxes_dropped"] += sum(t.dropped for t in plan.tiles)
        lost_by_class.update(names[c] for c in plan.lost)
    tiled = [p for p in plans if p.tiled]
    return {
        "settings": settings_record(tiling),
        "source_dataset": Path(config.processed_dir).name,
        "source_manifest_md5": _manifest_md5(config),
        "images_considered": len(plans),
        "decisions": dict(sorted(reasons.items())),
        "splits": {s: dict(c) for s, c in per_split.items()},
        "countries": {c: dict(v) for c, v in sorted(per_country.items())},
        "boxes_lost_by_class": {names[k]: lost_by_class[names[k]] for k in sorted(names)},
        "tiled_composition": composition([p.image for p in tiled], names),
        "tiles": sum(len(p.kept_tiles) for p in tiled),
        "box_size_comparison": box_size_comparison(
            plans, tiling, names, config.validation.small_after_resize_px
        ),
    }


def _manifest_md5(config: DataConfig) -> str:
    manifest = Path(config.processed_dir) / "manifest.csv"
    return hashlib.md5(manifest.read_bytes(), usedforsecurity=False).hexdigest()


def tiles_problems(tiles_root: Path, dataset_root: Path) -> list[str]:
    """Why the tiled dataset cannot be combined with `dataset_root` (empty list: it can)."""
    summary_file = tiles_root / "summary.json"
    if not summary_file.is_file() or not (tiles_root / "sources.csv").is_file():
        return [f"{tiles_root}: summary.json or sources.csv missing (dvc pull package_tiles)"]
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    manifest = dataset_root / "manifest.csv"
    if not manifest.is_file():
        return [f"{manifest} not found"]
    actual = hashlib.md5(manifest.read_bytes(), usedforsecurity=False).hexdigest()
    if summary.get("source_manifest_md5") != actual:
        return [
            f"{tiles_root.name} was cut from another dataset version (manifest MD5 "
            f"{summary.get('source_manifest_md5')}, this dataset {actual}): re-run `dvc repro tile`"
        ]
    return []


def plan_dataset(config: DataConfig) -> list[ImagePlan]:
    if config.tiling is None:
        raise TilingError("no `tiling` section in the data config")
    root = Path(config.processed_dir)
    images, problems = read_dataset(root, config.num_classes)
    if problems:
        raise TilingError(f"{len(problems)} label problems in {root}, e.g. {problems[0]}")
    if not images:
        raise TilingError(f"{root / 'manifest.csv'} lists no images")
    clashing = [i.stem for i in images if SEPARATOR in i.stem]
    if clashing:
        raise TilingError(f"image IDs must not contain {SEPARATOR!r}: {clashing[:3]}")
    return [plan_image(image, config.tiling) for image in images]


def build_tiles(config: DataConfig, workers: int = 1) -> dict[str, Any]:
    """Run the whole ``tile`` stage. The output folder is rebuilt from scratch."""
    plans = plan_dataset(config)
    tiling = config.tiling
    assert tiling is not None
    tiled = [p for p in plans if p.tiled]
    try:
        originals = original_paths(config, [p.image for p in tiled])
    except SubsetError as exc:
        raise TilingError(str(exc)) from exc
    out = Path(tiling.output_dir)
    remove_tree(out)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    tasks = []
    for plan in tiled:
        image = plan.image
        source = Path(config.raw_dir) / originals[image.stem]
        if not source.is_file():
            raise TilingError(
                f"original image not found: {source}. Tiling needs the raw dataset: "
                "`dvc pull download` (or `dvc repro download`)."
            )
        crops = []
        for tile in plan.kept_tiles:
            tile_id = tile.window.tile_id(image.stem)
            w = tile.window
            label = out / "labels" / image.split / f"{tile_id}.txt"
            write_text_lf(label, "".join(f"{b.to_line()}\n" for b in tile.boxes))
            crops.append(
                ((w.x0, w.y0, w.x1, w.y1), out / "images" / image.split / f"{tile_id}.jpg")
            )
        tasks.append(TileTask(source, (image.width, image.height), plan.scaled, tuple(crops), tiling.jpeg_quality))  # fmt: skip

    written, step = 0, max(1, len(tasks) // 10)
    for done, count in enumerate(_parallel(tasks, workers), 1):
        written += count
        if done % step == 0 or done == len(tasks):
            logger.info(f"tiled {done}/{len(tasks)} images ({written} tiles)")

    write_text_lf(out / "manifest.csv", _csv(MANIFEST_COLUMNS, manifest_rows(plans)))
    write_text_lf(out / "sources.csv", _csv(SOURCE_COLUMNS, source_rows(plans)))
    dataset_yaml = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": config.num_classes,
        "names": config.class_names,
    }
    header = (
        "# Tiles only, generated by `roadvision-data tile`. Training combines them with the\n"
        "# whole (untiled) images of the converted dataset: roadvision.training.dataset.\n"
    )
    write_text_lf(out / "dataset.yaml", header + yaml.safe_dump(dataset_yaml, sort_keys=False))
    summary = summarize(plans, config)
    write_text_lf(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


# --------------------------------------------------------------------------- report
def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def render_report(summary: dict[str, Any], small_px: float) -> str:
    s = summary["settings"]
    key = f"share_below_{small_px:g}px"
    lines = [
        "# Tiling report",
        "",
        "Generated by `roadvision-data tile` (or `tile-report` for the box sizes only). "
        "Do not edit: re-run the stage. Settings: `tiling` in `configs/data.yaml`.",
        "",
        f"- tile {s['tile_size']} px, overlap >= {s['overlap']:.0%}, originals resized by "
        f"{s['source_scale']} before tiling;",
        f"- a cut box is kept when >= {s['min_area_ratio']:.0%} of it is inside the tile and "
        f"it is >= {s['min_box_px']} px thick;",
        f"- {s['empty_tile_fraction']:.0%} of the empty TRAINING tiles are kept; validation "
        "and test keep every tile;",
        "- tiles inherit the split and the leakage group of their image (no tile of a "
        "training image is in validation or test).",
        "",
        "## Decisions",
        "",
        "| Decision | Images |",
        "|---|---:|",
        *(f"| {k} | {v} |" for k, v in summary["decisions"].items()),
        "",
    ]
    if summary.get("splits"):
        lines += [
            "## Tiles per split",
            "",
            "| Split | Whole images | Tiled images | Windows | Tiles kept | Empty kept "
            "| Empty dropped | Boxes | Complete | Cut only | Lost |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for split, c in summary["splits"].items():
            lines.append(
                f"| {split} | {c.get('whole_images', 0)} | {c.get('tiled_images', 0)} | "
                f"{c.get('windows', 0)} | {c.get('tiles_kept', 0)} | "
                f"{c.get('empty_tiles_kept', 0)} | {c.get('empty_tiles_dropped', 0)} | "
                f"{c.get('boxes', 0)} | {c.get('boxes_complete', 0)} | "
                f"{c.get('boxes_cut_only', 0)} | {c.get('boxes_lost', 0)} |"
            )
        lines += [
            "",
            "*Complete*: whole in at least one tile. *Cut only*: larger than a tile or always "
            "cut, kept as clipped parts. *Lost*: no tile kept any part of it (by class: "
            + ", ".join(f"{k} {v}" for k, v in summary["boxes_lost_by_class"].items())
            + ").",
            "",
        ]
    lines += [
        "## Box sizes the network sees (shorter side, px)",
        "",
        f"Whole image at each size versus tiled input. Threshold: {small_px:g} px.",
        "",
        "| Input | Boxes | p5 | p25 | p50 | Below threshold | COCO small/medium/large |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, profile in summary["box_size_comparison"].items():
        pct = profile["shorter_side_px"] or {}
        coco = profile["coco_size"]
        lines.append(
            f"| {name} | {profile['boxes']} | {pct.get('p5', 'n/a')} | {pct.get('p25', 'n/a')} "
            f"| {pct.get('p50', 'n/a')} | {_pct(profile[key])} | "
            f"{coco['small']}/{coco['medium']}/{coco['large']} |"
        )
    lines += ["", "### By country (share below threshold)", ""]
    inputs = list(summary["box_size_comparison"])
    lines += ["| Country | " + " | ".join(inputs) + " |", "|---|" + "---:|" * len(inputs)]
    countries = summary["box_size_comparison"][inputs[0]]["by_country"]
    for country in countries:
        cells = [
            _pct(summary["box_size_comparison"][i]["by_country"][country][key]) for i in inputs
        ]
        lines.append(f"| {country} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


SIZE_KEYS = ("settings", "source_dataset", "images_considered", "decisions", "box_size_comparison")


def write_box_sizes(sizes: dict[str, Any], config: DataConfig) -> Path:
    """``box_sizes.json`` / ``.md``: identical whether written by ``tile`` or ``tile-report``."""
    assert config.tiling is not None
    report_dir = Path(config.tiling.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_text_lf(report_dir / "box_sizes.json", json.dumps(sizes, indent=2) + "\n")
    small = config.validation.small_after_resize_px
    write_text_lf(report_dir / "box_sizes.md", render_report(sizes, small))
    return report_dir / "box_sizes.md"


def write_report(summary: dict[str, Any], config: DataConfig) -> Path:
    """The committed tiling report: README.md, summary.json and the box-size comparison."""
    assert config.tiling is not None
    report_dir = Path(config.tiling.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_text_lf(report_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    small = config.validation.small_after_resize_px
    write_text_lf(report_dir / "README.md", render_report(summary, small))
    write_box_sizes({k: summary[k] for k in SIZE_KEYS}, config)
    return report_dir / "README.md"


def box_size_report(config: DataConfig) -> dict[str, Any]:
    """Only the size comparison: needs the converted dataset, not the raw images."""
    plans = plan_dataset(config)
    tiling = config.tiling
    assert tiling is not None
    reasons = Counter("tiled" if p.tiled else p.reason for p in plans)
    return {  # same keys and values as SIZE_KEYS of the full summary
        "settings": settings_record(tiling),
        "source_dataset": Path(config.processed_dir).name,
        "images_considered": len(plans),
        "decisions": dict(sorted(reasons.items())),
        "box_size_comparison": box_size_comparison(
            plans, tiling, config.class_names, config.validation.small_after_resize_px
        ),
    }
