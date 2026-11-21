"""Class-aware sampling of the training images: Repeat Factor Sampling (RFS).

RoadVision's classes are imbalanced (RDD2022 training split: 20,810 longitudinal cracks,
5,236 potholes), and the imbalance differs by country. RFS (Gupta et al., "LVIS", CVPR
2019) draws images containing rare classes more often, *without touching any annotation*:

* ``f(c)``: share of training images that contain class ``c`` (image level, not objects);
* ``r(c) = max(1, sqrt(t / f(c)))``: classes present in at least a share ``t`` of the
  images are not oversampled, rarer ones are, with the square root damping the effect;
* ``r(i) = max_{c in i} r(c)``: an image is repeated for its rarest class; images without
  objects keep ``r = 1``; ``r(i)`` is capped at ``max_repeat``.

Ultralytics has no sampler hook, so the repetition is written into the training image
list: an image with ``r(i) = 1.7`` is listed once, plus once more with probability 0.7
(a seeded draw, identical on every machine, fixed for the whole run). Mosaic and the
other augmentations still vary every copy. Validation and test lists are never
resampled, so metrics stay comparable with unweighted runs.

Ultralytics keeps repeated lines (``BaseDataset.get_img_files`` reads every line); the
training callback checks the number of images the trainer really loaded against the list
and stops the run if they differ, so a version that deduplicates cannot silently turn an
RFS experiment into an unweighted one.

RFS and ``cls_pw`` (loss weighting) correct the same imbalance; the experiment config
refuses both at once (they would compound).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roadvision.data.split import stable_key


@dataclass(frozen=True)
class SamplingPlan:
    repeats: list[int]  # copies of each training image in the list
    class_factors: dict[int, float]  # r(c)
    summary: dict[str, Any]


def classes_in_label(path: Path) -> frozenset[int]:
    if not path.is_file():
        return frozenset()
    return frozenset(
        int(line.split()[0])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def class_factors(
    presence: Sequence[frozenset[int]], num_classes: int, threshold: float
) -> dict[int, float]:
    """``r(c) = max(1, sqrt(t / f(c)))`` for every class present in at least one image."""
    total = len(presence)
    counts = Counter(c for classes in presence for c in classes)
    return {
        c: max(1.0, math.sqrt(threshold / (counts[c] / total)))
        for c in range(num_classes)
        if counts[c]
    }


def image_factor(classes: frozenset[int], factors: Mapping[int, float], cap: float) -> float:
    return min(cap, max((factors[c] for c in classes), default=1.0))


def draw(factor: float, key: str, seed: int) -> int:
    """``floor(r)`` copies, plus one with probability ``r - floor(r)`` (seeded)."""
    whole = math.floor(factor)
    fraction = factor - whole
    u = int(stable_key(seed, f"rfs:{key}")[:12], 16) / 16**12
    return whole + (1 if u < fraction else 0)


def repeat_factor_plan(
    presence: Sequence[frozenset[int]],
    keys: Sequence[str],
    *,
    num_classes: int,
    threshold: float,
    max_repeat: float,
    seed: int,
    class_names: Mapping[int, str],
) -> SamplingPlan:
    """Copies of each image, and the evidence: frequencies before and after resampling."""
    factors = class_factors(presence, num_classes, threshold)
    repeats = [
        draw(image_factor(classes, factors, max_repeat), key, seed)
        for classes, key in zip(presence, keys, strict=True)
    ]
    total, listed = len(presence), sum(repeats)
    before = Counter(c for classes in presence for c in classes)
    after: Counter[int] = Counter()
    for classes, n in zip(presence, repeats, strict=True):
        for c in classes:
            after[c] += n
    per_class = {
        class_names[c]: {
            "images": before[c],
            "image_share": round(before[c] / total, 4) if total else None,
            "repeat_factor": round(factors.get(c, 1.0), 4),
            "listed_images": after[c],
            "listed_share": round(after[c] / listed, 4) if listed else None,
        }
        for c in range(num_classes)
    }
    summary = {
        "strategy": "repeat_factor",
        "threshold": threshold,
        "max_repeat": max_repeat,
        "seed": seed,
        "images": total,
        "listed_images": listed,
        "oversampled_images": sum(n > 1 for n in repeats),
        "background_images": sum(not classes for classes in presence),
        "per_class": per_class,
    }
    return SamplingPlan(repeats, factors, summary)
