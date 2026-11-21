"""Read a converted (or tiled) YOLO dataset with checked labels, and describe it.

Shared by the development subsets, the experimental split protocols and the tiling report:

* :func:`read_dataset` parses every label file listed in ``manifest.csv`` and reports each
  problem (missing file, malformed line, class out of range, coordinates outside the image,
  zero-area box, object count different from the manifest). Nothing is silently skipped.
* :func:`composition` counts images per country, objects and images per class, multi-class
  images and class co-occurrence.
* :func:`size_profile` gives the size every box has *as the network sees it* at a given
  input size (YOLO letterboxes the image's long side to ``imgsz``), the share of boxes
  below a "hard to learn" threshold, and COCO-style small/medium/large counts.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EPS = 1e-6  # tolerance for coordinates written with 6 decimals
COCO_SMALL, COCO_LARGE = 32**2, 96**2  # area thresholds in (input) pixels
PERCENTILES = (5, 25, 50, 75, 95)


@dataclass(frozen=True, slots=True)
class Box:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float


@dataclass(frozen=True, slots=True)
class LabelledImage:
    split: str
    country: str
    stem: str
    image: str  # relative to the dataset root
    label: str
    group: str
    width: int  # original image size (labels are normalised to it)
    height: int
    boxes: tuple[Box, ...]

    def counts(self, num_classes: int) -> tuple[int, ...]:
        found = Counter(b.class_id for b in self.boxes)
        return tuple(found.get(k, 0) for k in range(num_classes))

    @property
    def classes(self) -> frozenset[int]:
        return frozenset(b.class_id for b in self.boxes)


def parse_label_line(line: str, num_classes: int) -> tuple[Box | None, str | None]:
    """One YOLO label line -> (box, None) or (None, problem)."""
    fields = line.split()
    if len(fields) != 5:
        return None, f"expected 5 fields, got {len(fields)}"
    try:
        class_id = int(fields[0])
        cx, cy, w, h = (float(v) for v in fields[1:])
    except ValueError:
        return None, "not numeric"
    if not 0 <= class_id < num_classes:
        return None, f"class {class_id} out of range 0..{num_classes - 1}"
    if not all(math.isfinite(v) for v in (cx, cy, w, h)):
        return None, "non-finite coordinate"
    if w <= 0 or h <= 0:
        return None, "zero or negative size"
    if cx - w / 2 < -EPS or cy - h / 2 < -EPS or cx + w / 2 > 1 + EPS or cy + h / 2 > 1 + EPS:
        return None, "box extends outside the image"
    return Box(class_id, cx, cy, w, h), None


def parse_label_file(path: Path, num_classes: int) -> tuple[list[Box], list[str]]:
    if not path.is_file():
        return [], [f"{path}: label file missing"]
    boxes, problems = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        box, problem = parse_label_line(line, num_classes)
        if box is None:
            problems.append(f"{path.name}:{number}: {problem}")
        else:
            boxes.append(box)
    return boxes, problems


def read_dataset(
    root: Path, num_classes: int, splits: Iterable[str] = ("train", "val", "test")
) -> tuple[list[LabelledImage], list[str]]:
    """Images of `splits` listed in ``root/manifest.csv`` with parsed labels, and problems."""
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        return [], [f"{manifest} not found: build or restore the dataset first"]
    wanted = set(splits)
    images, problems = [], []
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] not in wanted:
                continue
            boxes, found = parse_label_file(root / row["label"], num_classes)
            problems.extend(found)
            expected = row.get("n_objects")
            if expected not in (None, "") and int(expected) != len(boxes) and not found:
                problems.append(
                    f"{row['label']}: {len(boxes)} objects, the manifest says {expected}"
                )
            images.append(
                LabelledImage(
                    split=row["split"],
                    country=row["country"],
                    stem=row["stem"],
                    image=row["image"],
                    label=row["label"],
                    group=row.get("group") or row["stem"],
                    width=int(row["width"]),
                    height=int(row["height"]),
                    boxes=tuple(boxes),
                )
            )
    return images, problems


# --------------------------------------------------------------------------- composition
def _share(part: float, whole: float) -> float | None:
    return round(part / whole, 4) if whole else None


def composition(images: Sequence[LabelledImage], class_names: Mapping[int, str]) -> dict[str, Any]:
    """Images per country, objects and images per class, multi-class images, co-occurrence."""
    per_country: Counter[str] = Counter()
    background: Counter[str] = Counter()
    multi: Counter[str] = Counter()
    objects: Counter[str] = Counter()
    with_class: Counter[str] = Counter()
    pairs: Counter[str] = Counter()
    country_class: dict[str, Counter[str]] = defaultdict(Counter)
    for image in images:
        per_country[image.country] += 1
        present = sorted(image.classes)
        if not present:
            background[image.country] += 1
        if len(present) > 1:
            multi[image.country] += 1
        for box in image.boxes:
            objects[class_names[box.class_id]] += 1
            country_class[image.country][class_names[box.class_id]] += 1
        for class_id in present:
            with_class[class_names[class_id]] += 1
        for i, a in enumerate(present):
            for b in present[i + 1 :]:
                pairs[f"{class_names[a]}+{class_names[b]}"] += 1
    names = [class_names[k] for k in sorted(class_names)]
    total_objects = sum(objects.values())
    return {
        "images": len(images),
        "objects": total_objects,
        "images_per_country": {
            c: {
                "images": n,
                "background": background[c],
                "multi_class": multi[c],
                "multi_class_share": _share(multi[c], n),
            }
            for c, n in sorted(per_country.items())
        },
        "objects_per_class": {
            name: {"objects": objects[name], "share": _share(objects[name], total_objects)}
            for name in names
        },
        "images_per_class": {name: with_class[name] for name in names},
        "multi_class_images": sum(multi.values()),
        "class_pairs": dict(sorted(pairs.items())),
        "country_class_objects": {
            c: {name: country_class[c][name] for name in names} for c in sorted(country_class)
        },
    }


# --------------------------------------------------------------------------- sizes
def percentiles(values: Sequence[float]) -> dict[str, float] | None:
    """Nearest-rank-interpolated percentiles (same definition as numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    result = {}
    for q in PERCENTILES:
        position = (len(ordered) - 1) * q / 100
        low, high = math.floor(position), math.ceil(position)
        value = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
        result[f"p{q}"] = round(value, 2)
    return result


def letterbox_scale(width: int, height: int, imgsz: int) -> float:
    """Factor YOLO applies to an image when its long side is resized to `imgsz`."""
    return imgsz / max(width, height)


def box_pixels(image: LabelledImage, box: Box, scale: float) -> tuple[float, float]:
    """Width and height in pixels of `box` once its image is scaled by `scale`."""
    return box.w * image.width * scale, box.h * image.height * scale


def coco_bucket(area: float) -> str:
    if area < COCO_SMALL:
        return "small"
    return "medium" if area < COCO_LARGE else "large"


ScaleFn = Callable[[LabelledImage], float]


def size_profile(
    images: Sequence[LabelledImage],
    scale_of: ScaleFn,
    class_names: Mapping[int, str],
    small_px: float,
) -> dict[str, Any]:
    """Box sizes as seen by the network when each image is scaled by ``scale_of(image)``."""
    shorter: list[float] = []
    by_class: dict[str, list[float]] = defaultdict(list)
    by_country: dict[str, list[float]] = defaultdict(list)
    buckets: Counter[str] = Counter()
    for image in images:
        scale = scale_of(image)
        for box in image.boxes:
            w, h = box_pixels(image, box, scale)
            side = min(w, h)
            shorter.append(side)
            by_class[class_names[box.class_id]].append(side)
            by_country[image.country].append(side)
            buckets[coco_bucket(w * h)] += 1

    def describe(values: Sequence[float]) -> dict[str, Any]:
        below = sum(v < small_px for v in values)
        return {
            "boxes": len(values),
            "shorter_side_px": percentiles(values),
            f"share_below_{small_px:g}px": _share(below, len(values)),
        }

    return {
        **describe(shorter),
        "coco_size": {k: buckets[k] for k in ("small", "medium", "large")},
        "by_class": {name: describe(by_class[name]) for name in sorted(by_class)},
        "by_country": {name: describe(by_country[name]) for name in sorted(by_country)},
    }


def whole_image_scale(imgsz: int) -> ScaleFn:
    return lambda image: letterbox_scale(image.width, image.height, imgsz)
