"""COCO-style detection metrics, computed by this project on whole original images.

Why not only Ultralytics' validator: a model trained on tiles is validated by Ultralytics on
*tiles*, so its numbers cannot be compared with a model validated on whole images. This
module scores every experiment the same way: predictions mapped back to the original
image (sliced inference for tiled models, :mod:`roadvision.training.predict`) against the
original ground truth, with the same matching and the same AP definition as COCO and
Ultralytics:

* detections of one class are sorted by score; each is matched greedily to the unmatched
  ground-truth box of that class, in the same image, with the highest IoU >= threshold;
* AP at one IoU threshold is the area under the precision envelope sampled at 101 recall
  points (``0, 0.01, ..., 1``); AP50-95 is the mean over thresholds 0.50:0.05:0.95;
* mAP is the mean over classes that have ground truth in the evaluated images;
* size buckets follow COCO: ground truth outside the bucket is *ignored* (neither a miss
  nor a match target that counts), as are detections matched to it and unmatched
  detections whose own area is outside the bucket. Areas are measured after resizing the
  image's long side to ``size_reference`` px (640 by default, what E0 sees), so the buckets
  are a property of the ground truth, identical for every experiment;
* precision, recall and F1 per class are read at the score threshold that maximises the
  mean F1 over classes (Ultralytics' convention), at IoU 0.5.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
SIZE_BUCKETS = {
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, float("inf")),
}


@dataclass(frozen=True, slots=True)
class Box:
    """Normalised ``x0, y0, x1, y1`` in [0, 1] of the original image."""

    image: str
    class_id: int
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0


@dataclass(frozen=True, slots=True)
class ImageInfo:
    key: str
    width: int  # original size, for areas
    height: int
    country: str = ""


def area_at_reference(box: Box, image: ImageInfo, reference: int) -> float:
    scale = reference / max(image.width, image.height)
    return (box.x1 - box.x0) * image.width * scale * (box.y1 - box.y0) * image.height * scale


def iou_matrix(dets: np.ndarray, gts: np.ndarray, aspect: float) -> np.ndarray:
    """IoU between rows of ``(n, 4)`` and ``(m, 4)`` normalised boxes.

    `aspect` (= height / width) restores pixel proportions; IoU is invariant to scaling
    both axes, so normalising x by the width and y by the height is enough.
    """
    if not len(dets) or not len(gts):
        return np.zeros((len(dets), len(gts)))
    d = dets.copy()
    g = gts.copy()
    d[:, [1, 3]] *= aspect
    g[:, [1, 3]] *= aspect
    x0 = np.maximum(d[:, None, 0], g[None, :, 0])
    y0 = np.maximum(d[:, None, 1], g[None, :, 1])
    x1 = np.minimum(d[:, None, 2], g[None, :, 2])
    y1 = np.minimum(d[:, None, 3], g[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_d = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    union = area_d[:, None] + area_g[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


@dataclass
class _ClassMatches:
    """Per detection (sorted by score): matched at each IoU threshold, ignored, score."""

    scores: list[float] = field(default_factory=list)
    matched: list[np.ndarray] = field(default_factory=list)  # bool per threshold
    ignored: list[np.ndarray] = field(default_factory=list)  # bool per threshold
    positives: int = 0  # ground truth that counts (not ignored)


def _match_image(
    dets: list[Box], gts: list[Box], gt_ignore: np.ndarray, det_out: np.ndarray, aspect: float
) -> tuple[np.ndarray, np.ndarray]:
    """COCO greedy matching in one image for one class.

    Returns ``matched`` and ``ignored``, both ``(len(dets), len(thresholds))``.
    """
    n, t = len(dets), len(IOU_THRESHOLDS)
    matched = np.zeros((n, t), dtype=bool)
    ignored = np.zeros((n, t), dtype=bool)
    if not n:
        return matched, ignored

    order_g = np.argsort(gt_ignore, kind="stable")  # real ground truth first, ignored last
    gt_arr = np.array([[g.x0, g.y0, g.x1, g.y1] for g in gts]).reshape(-1, 4)[order_g]
    gt_ign = gt_ignore[order_g]
    det_arr = np.array([[d.x0, d.y0, d.x1, d.y1] for d in dets])
    ious = iou_matrix(det_arr, gt_arr, aspect)

    for k, threshold in enumerate(IOU_THRESHOLDS):
        taken = np.zeros(len(gts), dtype=bool)
        for i in range(n):
            best, best_j = min(threshold, 1 - 1e-10), -1
            for j in range(len(gts)):
                if taken[j]:
                    continue
                if best_j > -1 and not gt_ign[best_j] and gt_ign[j]:
                    break  # a real match found: never prefer an ignored one
                if ious[i, j] < best:
                    continue
                best, best_j = ious[i, j], j
            if best_j == -1:
                ignored[i, k] = det_out[i]  # unmatched and outside the bucket
                continue
            taken[best_j] = True
            matched[i, k] = True
            ignored[i, k] = gt_ign[best_j]
    return matched, ignored


def _average_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    """101-point interpolated AP (COCO): envelope of precision, sampled at recall points."""
    if not len(precision):
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(index < len(envelope), envelope[np.minimum(index, len(envelope) - 1)], 0.0)
    return float(sampled.mean())


def evaluate(
    detections: Iterable[Box],
    ground_truth: Iterable[Box],
    images: Mapping[str, ImageInfo],
    class_names: Mapping[int, str],
    *,
    bucket: str | None = None,
    size_reference: int = 640,
    max_detections: int = 300,
) -> dict[str, Any]:
    """AP per class (at each IoU threshold), mAP50, mAP50-95, and P/R/F1 per class."""
    lo, hi = SIZE_BUCKETS[bucket] if bucket else (0.0, float("inf"))

    dets_by: dict[tuple[str, int], list[Box]] = defaultdict(list)
    per_image: dict[str, list[Box]] = defaultdict(list)
    for det in detections:
        if det.image in images:
            per_image[det.image].append(det)
    for image_key, boxes in per_image.items():  # Ultralytics / COCO keep the best max_det
        for det in sorted(boxes, key=lambda b: -b.score)[:max_detections]:
            dets_by[(image_key, det.class_id)].append(det)

    gts_by: dict[tuple[str, int], list[Box]] = defaultdict(list)
    for gt in ground_truth:
        if gt.image in images:
            gts_by[(gt.image, gt.class_id)].append(gt)

    classes: dict[int, _ClassMatches] = defaultdict(_ClassMatches)
    for pair in set(dets_by) | set(gts_by):
        image_key, class_id = pair
        image = images[image_key]
        dets = sorted(dets_by.get(pair, []), key=lambda b: -b.score)
        gts = gts_by.get(pair, [])

        gt_area = np.array([area_at_reference(g, image, size_reference) for g in gts])
        gt_ignore = (gt_area < lo) | (gt_area >= hi) if len(gts) else np.zeros(0, dtype=bool)

        det_area = np.array([area_at_reference(d, image, size_reference) for d in dets])
        det_out = (det_area < lo) | (det_area >= hi) if len(dets) else np.zeros(0, dtype=bool)

        matched, ignored = _match_image(dets, gts, gt_ignore, det_out, image.height / image.width)
        record = classes[class_id]
        record.positives += int((~gt_ignore).sum())
        for i, det in enumerate(dets):
            record.scores.append(det.score)
            record.matched.append(matched[i])
            record.ignored.append(ignored[i])

    per_class: dict[str, dict[str, float]] = {}
    curves: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for class_id in sorted(class_names):
        found = classes.get(class_id)
        if found is None or found.positives == 0:
            continue  # COCO: a class without (counted) ground truth is not averaged

        if found.scores:
            order = np.argsort(-np.array(found.scores), kind="stable")
            scores = np.array(found.scores)[order]
            matched = np.array(found.matched)[order]
            ignored = np.array(found.ignored)[order]
        else:
            scores = np.zeros(0)
            matched = ignored = np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)

        tp = np.cumsum(matched & ~ignored, axis=0)
        fp = np.cumsum(~matched & ~ignored, axis=0)
        recall = tp / found.positives
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
        aps = [
            _average_precision(precision[:, k], recall[:, k]) for k in range(len(IOU_THRESHOLDS))
        ]
        per_class[class_names[class_id]] = {
            "AP50": aps[0],
            "AP75": aps[5],
            "AP50-95": float(np.mean(aps)),
            "objects": float(found.positives),
        }
        keep = ~ignored[:, 0]
        curves[class_id] = (scores[keep], precision[keep, 0], recall[keep, 0])

    result: dict[str, Any] = {
        "bucket": bucket or "all",
        "classes_evaluated": len(per_class),
        "mAP50": float(np.mean([v["AP50"] for v in per_class.values()])) if per_class else None,
        "mAP50-95": (
            float(np.mean([v["AP50-95"] for v in per_class.values()])) if per_class else None
        ),
        "per_class": per_class,
    }

    if bucket is None and curves:
        threshold, values = operating_point(curves, class_names)
        result["operating_score"] = threshold
        for name, numbers in values.items():
            per_class[name].update(numbers)
        result["precision"] = float(np.mean([v["precision"] for v in values.values()]))
        result["recall"] = float(np.mean([v["recall"] for v in values.values()]))

    return result


def operating_point(
    curves: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    class_names: Mapping[int, str],
) -> tuple[float, dict[str, dict[str, float]]]:
    """Score threshold maximising the mean F1 over classes (IoU 0.5), and P/R/F1 there."""
    grid = np.linspace(0.0, 1.0, 1001)

    def at(scores: np.ndarray, values: np.ndarray, threshold: float) -> float:
        kept = np.searchsorted(-scores, -threshold, side="right")  # detections >= threshold
        return float(values[kept - 1]) if kept > 0 else 0.0

    best_threshold, best_f1 = 0.0, -1.0
    for threshold in grid:
        f1s = []
        for scores, precision, recall in curves.values():
            p, r = at(scores, precision, threshold), at(scores, recall, threshold)
            f1s.append(2 * p * r / (p + r) if p + r > 0 else 0.0)
        mean = float(np.mean(f1s))
        if mean > best_f1 + 1e-12:
            best_threshold, best_f1 = float(threshold), mean

    values = {}
    for class_id, (scores, precision, recall) in curves.items():
        p, r = at(scores, precision, best_threshold), at(scores, recall, best_threshold)
        values[class_names[class_id]] = {
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r > 0 else 0.0,
        }
    return best_threshold, values


def full_report(
    detections: Sequence[Box],
    ground_truth: Sequence[Box],
    images: Mapping[str, ImageInfo],
    class_names: Mapping[int, str],
    size_reference: int = 640,
) -> dict[str, Any]:
    """Overall, per size bucket and per country."""
    report = evaluate(detections, ground_truth, images, class_names, size_reference=size_reference)
    report["size_reference_px"] = size_reference
    report["sizes"] = {
        bucket: evaluate(
            detections,
            ground_truth,
            images,
            class_names,
            bucket=bucket,
            size_reference=size_reference,
        )
        for bucket in SIZE_BUCKETS
    }
    countries = sorted({i.country for i in images.values() if i.country})
    report["countries"] = {}

    for country in countries:
        subset = {k: v for k, v in images.items() if v.country == country}
        result = evaluate(
            detections, ground_truth, subset, class_names, size_reference=size_reference
        )
        report["countries"][country] = {
            "images": len(subset),
            "mAP50": result["mAP50"],
            "mAP50-95": result["mAP50-95"],
            "per_class": {
                k: {m: v[m] for m in ("AP50", "AP50-95", "objects")}
                for k, v in result["per_class"].items()
            },
        }
    return report
