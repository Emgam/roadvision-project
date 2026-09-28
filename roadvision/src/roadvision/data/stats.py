"""Dataset statistics computed from validation records.

Only *usable* images (readable, with a parseable annotation) and *valid* objects (known
class, real geometry) are counted in the distributions: they are what training will see.
Boxes are clipped to the image before measuring, exactly as the conversion will do.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from roadvision.data.validate import (
    DESCRIPTIONS,
    SEVERITY,
    ImageRecord,
    IssueCode,
    Severity,
    ValidationResult,
)
from roadvision.utils.config import DataConfig

PERCENTILES = (5, 25, 50, 75, 95)
_SEVERITY_ORDER = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}


@dataclass(frozen=True, slots=True)
class Box:
    """A valid object clipped to its image."""

    country: str
    class_id: int
    x0: float
    y0: float
    x1: float
    y1: float
    image_width: int
    image_height: int

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def describe(values: np.ndarray | list[float], digits: int = 2) -> dict[str, float] | None:
    """Count, mean and percentiles of `values` (None if empty)."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return None
    result = {"n": int(array.size), "mean": _round(array.mean(), digits)}
    for p, value in zip(PERCENTILES, np.percentile(array, PERCENTILES), strict=True):
        result[f"p{p}"] = _round(value, digits)
    return result


def valid_boxes(result: ValidationResult) -> list[Box]:
    usable = {(i.country, i.stem): i for i in result.images if i.usable}
    boxes = []
    for obj in result.objects:
        image = usable.get((obj.country, obj.stem))
        if image is None or not obj.valid or obj.class_id is None:
            continue
        if image.width is None or image.height is None:  # cannot happen for usable images
            continue
        boxes.append(
            Box(
                country=obj.country,
                class_id=obj.class_id,
                x0=max(obj.xmin or 0.0, 0.0),
                y0=max(obj.ymin or 0.0, 0.0),
                x1=min(obj.xmax or 0.0, float(image.width)),
                y1=min(obj.ymax or 0.0, float(image.height)),
                image_width=image.width,
                image_height=image.height,
            )
        )
    return boxes


# --------------------------------------------------------------------------- validation summary
def summarize_validation(result: ValidationResult) -> dict[str, Any]:
    """Counts per country and per issue code: the headline of the validation."""
    per_country: dict[str, dict[str, Any]] = {}
    for country in result.countries:
        images = [i for i in result.images if i.country == country]
        objects = [o for o in result.objects if o.country == country]
        usable = {i.stem for i in images if i.usable}
        found = sum(bool(i.image_file) for i in images)
        expected = result.expected_counts.get(country)
        per_country[country] = {
            "images_found": found,
            "annotations_found": sum(bool(i.annotation_file) for i in images),
            "expected_images": expected,
            "matches_expected": None if expected is None else found == expected,
            "usable_images": sum(i.usable for i in images),
            "objects": len(objects),
            # valid objects in usable images: exactly what training can use
            "valid_objects": sum(o.valid and o.stem in usable for o in objects),
        }
    totals = {
        key: sum(c[key] for c in per_country.values())
        for key in (
            "images_found",
            "annotations_found",
            "usable_images",
            "objects",
            "valid_objects",
        )
    }

    by_code: dict[IssueCode, Counter[str]] = defaultdict(Counter)
    for issue in result.issues:
        by_code[issue.code][issue.country] += 1
    issues = {
        code.value: {
            "severity": SEVERITY[code].value,
            "description": DESCRIPTIONS[code],
            "total": sum(counts.values()),
            "by_country": dict(sorted(counts.items())),
        }
        for code, counts in sorted(
            by_code.items(), key=lambda item: (_SEVERITY_ORDER[SEVERITY[item[0]]], item[0].value)
        )
    }

    duplicate_groups = Counter(i.md5 for i in result.images if i.md5)
    groups = [n for n in duplicate_groups.values() if n > 1]
    return {
        "countries": per_country,
        "totals": totals,
        "issues": issues,
        "exact_duplicates": {"groups": len(groups), "images": sum(groups)},
    }


# --------------------------------------------------------------------------- statistics
def _image_stats(images: list[ImageRecord]) -> dict[str, Any]:
    usable = [i for i in images if i.usable]
    per_image = np.array([i.n_valid_objects for i in usable], dtype=float)
    histogram = Counter(min(i.n_valid_objects, 10) for i in usable)
    return {
        "usable": len(usable),
        "background": int((per_image == 0).sum()),
        "objects_per_image": {
            "mean": _round(per_image.mean(), 3) if per_image.size else None,
            "max": int(per_image.max()) if per_image.size else None,
            "histogram": {("10+" if k == 10 else str(k)): histogram[k] for k in sorted(histogram)},
        },
        "resolutions": dict(sorted(Counter(f"{i.width}x{i.height}" for i in usable).items())),
    }


def _box_stats(boxes: list[Box]) -> dict[str, Any]:
    widths = np.array([b.width for b in boxes])
    heights = np.array([b.height for b in boxes])
    areas = np.array([b.width * b.height / (b.image_width * b.image_height) for b in boxes])
    return {
        "width_px": describe(widths),
        "height_px": describe(heights),
        "shorter_side_px": describe(np.minimum(widths, heights) if boxes else []),
        "area_fraction": describe(areas, digits=5),
        "aspect_ratio_w_over_h": describe(widths / heights if boxes else [], digits=3),
    }


def _small_after_resize(
    boxes: list[Box], imgsz: int, threshold: float, key: str, names: dict[int, str]
) -> dict[str, float]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for box in boxes:
        scale = imgsz / max(box.image_width, box.image_height)
        group = box.country if key == "country" else names[box.class_id]
        groups[group].append(min(box.width, box.height) * scale < threshold)
    return {group: _round(np.mean(flags)) for group, flags in sorted(groups.items())}


def compute_statistics(result: ValidationResult, config: DataConfig) -> dict[str, Any]:
    names = config.class_names
    boxes = valid_boxes(result)

    class_counts: dict[str, dict[str, int]] = {}
    for country in result.countries:
        counts = Counter(names[b.class_id] for b in boxes if b.country == country)
        class_counts[country] = {name: counts[name] for name in names.values()}
    class_counts["total"] = {
        name: sum(class_counts[c][name] for c in result.countries) for name in names.values()
    }

    other_labels: dict[str, Counter[str]] = defaultdict(Counter)
    for obj in result.objects:
        if obj.class_id is None and obj.label:
            other_labels[obj.label][obj.country] += 1

    threshold = config.validation.small_after_resize_px
    small_after_resize = {}
    for imgsz in config.validation.analysis_imgsz:
        flags = [
            min(b.width, b.height) * imgsz / max(b.image_width, b.image_height) < threshold
            for b in boxes
        ]
        small_after_resize[str(imgsz)] = {
            "overall": _round(np.mean(flags)) if flags else None,
            "by_country": _small_after_resize(boxes, imgsz, threshold, "country", names),
            "by_class": _small_after_resize(boxes, imgsz, threshold, "class", names),
        }

    return {
        "images": {
            country: _image_stats([i for i in result.images if i.country == country])
            for country in result.countries
        },
        "class_counts": class_counts,
        "other_labels": {
            label: dict(sorted(counts.items())) for label, counts in sorted(other_labels.items())
        },
        "boxes_by_class": {
            name: _box_stats([b for b in boxes if b.class_id == class_id])
            for class_id, name in names.items()
        },
        "boxes_by_country": {
            country: _box_stats([b for b in boxes if b.country == country])
            for country in result.countries
        },
        "small_after_resize": {
            "threshold_px": threshold,
            "definition": "shorter box side below threshold after resizing the image's long side to imgsz",
            "imgsz": small_after_resize,
        },
        "coordinates": {
            "valid_boxes": len(boxes),
            "xmin_at_0": sum(b.x0 == 0 for b in boxes),
            "ymin_at_0": sum(b.y0 == 0 for b in boxes),
            "xmax_at_width": sum(b.x1 == b.image_width for b in boxes),
            "ymax_at_height": sum(b.y1 == b.image_height for b in boxes),
            "non_integer": sum(
                not float(v).is_integer() for b in boxes for v in (b.x0, b.y0, b.x1, b.y1)
            ),
        },
    }
