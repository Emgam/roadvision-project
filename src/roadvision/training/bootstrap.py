"""Paired bootstrap of whole-image mAP: is a difference between two models larger than noise?

One validation split, one seed per model: a difference of a few tenths of a point can come
from which images happen to be in the split. The paired bootstrap answers that without
retraining anything:

1. every model's saved predictions (``evaluate --save-predictions``) are matched to the
   ground truth ONCE, image by image, exactly as :mod:`.coco_eval` does (greedy matching per
   class, the best 300 detections per image, IoU thresholds 0.50:0.05:0.95);
2. a resample draws the validation images with replacement, country by country (each
   country keeps its number of images), and gives each image a weight: how often it was
   drawn. Matching never crosses images, so a resample only reweights the matched
   detections; nothing is matched again;
3. every model is scored on the SAME resample, so their difference is paired, and the
   2.5 and 97.5 percentiles of the differences over many resamples are a 95% interval.

With every weight equal to 1 the result is the evaluator's own mAP (tested).
"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roadvision.training.coco_eval import (
    IOU_THRESHOLDS,
    Box,
    ImageInfo,
    _average_precision,
    _match_image,
)


@dataclass(frozen=True)
class _ClassTable:
    image_index: np.ndarray  # (n,) image of each detection, detections sorted by score
    matched: np.ndarray  # (n, thresholds) bool
    positives: np.ndarray  # (images,) ground-truth boxes of this class per image


@dataclass(frozen=True)
class MatchTable:
    """One model's detections matched to the ground truth, image by image."""

    images: tuple[str, ...]
    classes: dict[str, _ClassTable]

    @staticmethod
    def build(
        detections: Iterable[Box],
        ground_truth: Iterable[Box],
        images: Mapping[str, ImageInfo],
        class_names: Mapping[int, str],
        max_detections: int = 300,
    ) -> MatchTable:
        keys = tuple(sorted(images))
        index = {key: i for i, key in enumerate(keys)}
        per_image: dict[str, list[Box]] = defaultdict(list)
        for det in detections:
            if det.image in index:
                per_image[det.image].append(det)
        dets_by: dict[tuple[str, int], list[Box]] = defaultdict(list)
        for key, boxes in per_image.items():  # as coco_eval: the best max_detections
            for det in sorted(boxes, key=lambda b: -b.score)[:max_detections]:
                dets_by[(key, det.class_id)].append(det)
        gts_by: dict[tuple[str, int], list[Box]] = defaultdict(list)
        for gt in ground_truth:
            if gt.image in index:
                gts_by[(gt.image, gt.class_id)].append(gt)

        rows: dict[int, list[tuple[float, int, int, np.ndarray]]] = defaultdict(list)
        positives = {c: np.zeros(len(keys), dtype=np.int64) for c in class_names}
        for key, class_id in sorted(set(dets_by) | set(gts_by)):
            if class_id not in class_names:
                continue
            image = images[key]
            dets = sorted(dets_by.get((key, class_id), []), key=lambda b: -b.score)
            gts = gts_by.get((key, class_id), [])
            positives[class_id][index[key]] += len(gts)
            matched, _ = _match_image(
                dets,
                gts,
                np.zeros(len(gts), dtype=bool),
                np.zeros(len(dets), dtype=bool),
                image.height / image.width,
            )
            for order, det in enumerate(dets):
                rows[class_id].append((det.score, index[key], order, matched[order]))

        tables: dict[str, _ClassTable] = {}
        for class_id, name in sorted(class_names.items()):
            found = rows.get(class_id, [])
            if found:
                scores = np.array([r[0] for r in found])
                image_index = np.array([r[1] for r in found], dtype=np.int64)
                order = np.array([r[2] for r in found], dtype=np.int64)
                sort = np.lexsort((order, image_index, -scores))  # score, then a fixed tie order
                matched = np.array([r[3] for r in found], dtype=bool)[sort]
                image_index = image_index[sort]
            else:
                image_index = np.zeros(0, dtype=np.int64)
                matched = np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
            tables[name] = _ClassTable(image_index, matched, positives[class_id])
        return MatchTable(keys, tables)

    def scores(self, weights: np.ndarray | None = None) -> dict[str, Any]:
        """mAP50, mAP50-95 and AP per class when image ``i`` counts ``weights[i]`` times."""
        w = np.ones(len(self.images)) if weights is None else np.asarray(weights, dtype=float)
        per_class: dict[str, dict[str, float]] = {}
        for name, table in self.classes.items():
            positives = float(w @ table.positives)
            if positives <= 0:
                continue  # as COCO: a class without ground truth in the sample is not averaged
            det_w = w[table.image_index][:, None]
            tp = np.cumsum(det_w * table.matched, axis=0)
            fp = np.cumsum(det_w * ~table.matched, axis=0)
            recall = tp / positives
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            aps = [
                _average_precision(precision[:, k], recall[:, k])
                for k in range(len(IOU_THRESHOLDS))
            ]
            per_class[name] = {"AP50": aps[0], "AP50-95": float(np.mean(aps))}
        if not per_class:
            return {"mAP50": None, "mAP50-95": None, "per_class": {}}
        return {
            "mAP50": float(np.mean([v["AP50"] for v in per_class.values()])),
            "mAP50-95": float(np.mean([v["AP50-95"] for v in per_class.values()])),
            "per_class": per_class,
        }


def read_predictions(path: Path) -> list[Box]:
    """``predictions.csv.gz`` written by ``roadvision-train evaluate --save-predictions``."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return [
            Box(
                row["image"],
                int(row["class_id"]),
                float(row["x0"]),
                float(row["y0"]),
                float(row["x1"]),
                float(row["y1"]),
                float(row["score"]),
            )
            for row in csv.DictReader(handle)
        ]


def _interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


def paired_bootstrap(
    tables: Mapping[str, MatchTable],
    strata: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Point scores, 95% intervals and paired differences ``a - b`` for each pair.

    `strata` gives each image's group (its country), in the tables' image order; images are
    drawn with replacement within their group, the same draw for every model.
    """
    names = list(tables)
    images = tables[names[0]].images
    if any(t.images != images for t in tables.values()):
        raise ValueError("every model must be matched on the same images")
    if len(strata) != len(images):
        raise ValueError("one stratum per image")
    groups: dict[str, list[int]] = defaultdict(list)
    for i, stratum in enumerate(strata):
        groups[stratum].append(i)
    members = [np.array(v, dtype=np.int64) for _, v in sorted(groups.items())]

    point = {n: tables[n].scores() for n in names}
    rng = np.random.default_rng(seed)
    draws = {n: {"mAP50": [], "mAP50-95": []} for n in names}
    for _ in range(resamples):
        weights = np.zeros(len(images))
        for idx in members:
            weights += np.bincount(idx[rng.integers(0, len(idx), len(idx))], minlength=len(images))
        for n in names:
            scored = tables[n].scores(weights)
            for metric in ("mAP50", "mAP50-95"):
                draws[n][metric].append(scored[metric])

    models = {
        n: {
            metric: {"point": point[n][metric], **_interval(np.array(draws[n][metric]))}
            for metric in ("mAP50", "mAP50-95")
        }
        for n in names
    }
    differences = {}
    for a, b in pairs:
        result = {}
        for metric in ("mAP50", "mAP50-95"):
            delta = np.array(draws[a][metric]) - np.array(draws[b][metric])
            result[metric] = {
                "point": point[a][metric] - point[b][metric],
                **_interval(delta),
                "share_not_better": float(np.mean(delta <= 0)),
            }
        differences[f"{a} - {b}"] = result
    return {
        "resamples": resamples,
        "seed": seed,
        "images": len(images),
        "strata": {s: len(v) for s, v in sorted(groups.items())},
        "models": models,
        "differences": differences,
    }
