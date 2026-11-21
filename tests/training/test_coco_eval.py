"""The project's own COCO-style evaluator, checked on cases computed by hand."""

from __future__ import annotations

import numpy as np
import pytest

from roadvision.training.coco_eval import (
    Box,
    ImageInfo,
    _average_precision,
    evaluate,
    full_report,
    iou_matrix,
)

NAMES = {0: "crack", 1: "pothole"}
IMAGES = {"a": ImageInfo("a", 640, 640, "Japan"), "b": ImageInfo("b", 640, 640, "Norway")}


def gt(image: str, c: int, x0: float, y0: float, x1: float, y1: float) -> Box:
    return Box(image, c, x0, y0, x1, y1)


def det(image: str, c: int, x0: float, y0: float, x1: float, y1: float, score: float) -> Box:
    return Box(image, c, x0, y0, x1, y1, score)


GT = [
    gt("a", 0, 0.1, 0.1, 0.3, 0.3),
    gt("a", 1, 0.5, 0.5, 0.7, 0.7),
    gt("b", 0, 0.2, 0.2, 0.6, 0.6),
]


def test_perfect_detections_score_one_and_no_detections_score_zero() -> None:
    perfect = [Box(g.image, g.class_id, g.x0, g.y0, g.x1, g.y1, 0.9) for g in GT]
    result = evaluate(perfect, GT, IMAGES, NAMES)
    assert result["mAP50"] == pytest.approx(1.0) and result["mAP50-95"] == pytest.approx(1.0)
    assert result["per_class"]["crack"]["objects"] == 2
    assert result["precision"] == pytest.approx(1.0) and result["recall"] == pytest.approx(1.0)
    empty = evaluate([], GT, IMAGES, NAMES)
    assert empty["mAP50"] == 0.0 and empty["classes_evaluated"] == 2


def test_iou_is_measured_in_pixels_even_for_wide_images() -> None:
    a = np.array([[0.0, 0.0, 0.5, 1.0]])
    b = np.array([[0.25, 0.0, 0.75, 1.0]])
    assert iou_matrix(a, b, aspect=0.5)[0, 0] == pytest.approx(1 / 3)  # scaling-invariant


def test_hand_computed_average_precision() -> None:
    # crack: 2 ground truths; detections by score: TP (a), FP, TP (b)
    dets = [
        det("a", 0, 0.1, 0.1, 0.3, 0.3, 0.9),
        det("a", 0, 0.7, 0.7, 0.9, 0.9, 0.8),
        det("b", 0, 0.2, 0.2, 0.6, 0.6, 0.7),
        det("a", 1, 0.5, 0.5, 0.7, 0.7, 0.6),
    ]
    result = evaluate(dets, GT, IMAGES, NAMES)
    # precision 1, 1/2, 2/3 at recall 0.5, 0.5, 1 -> envelope 1 up to r=0.5, 2/3 after
    expected = (51 * 1.0 + 50 * (2 / 3)) / 101
    assert result["per_class"]["crack"]["AP50"] == pytest.approx(expected)
    assert result["per_class"]["pothole"]["AP50"] == pytest.approx(1.0)
    assert result["mAP50"] == pytest.approx((expected + 1.0) / 2)


def test_iou_thresholds_shape_ap50_95() -> None:
    # IoU of this detection with its ground truth is 0.64 / 1.0: counts up to threshold 0.6
    box = det("a", 1, 0.5, 0.5, 0.66, 0.66, 0.9)
    result = evaluate([box], [GT[1]], IMAGES, NAMES)
    iou = (0.16 * 0.16) / (0.2 * 0.2)
    assert iou == pytest.approx(0.64)
    assert result["per_class"]["pothole"]["AP50"] == pytest.approx(1.0)
    assert result["per_class"]["pothole"]["AP50-95"] == pytest.approx(3 / 10)  # 0.50, 0.55, 0.60


def test_a_ground_truth_is_matched_once_and_duplicates_are_false_positives() -> None:
    dup = [det("a", 1, 0.5, 0.5, 0.7, 0.7, 0.9), det("a", 1, 0.5, 0.5, 0.7, 0.7, 0.8)]
    result = evaluate(dup, [GT[1]], IMAGES, NAMES)
    assert result["per_class"]["pothole"]["AP50"] == pytest.approx(1.0)  # TP first, then FP
    assert result["per_class"]["pothole"]["precision"] == pytest.approx(1.0)  # operating point


def test_classes_without_ground_truth_are_not_averaged() -> None:
    stray = [det("a", 1, 0.1, 0.1, 0.2, 0.2, 0.9)]
    result = evaluate(stray, [GT[0]], IMAGES, NAMES)
    assert set(result["per_class"]) == {"crack"} and result["classes_evaluated"] == 1


def test_size_buckets_ignore_ground_truth_outside_the_bucket() -> None:
    # at 640 px: box a/crack is 128x128 (large), the small box is 16x16 (small)
    small = gt("a", 0, 0.5, 0.5, 0.525, 0.525)
    truth = [GT[0], small]
    dets = [Box(g.image, g.class_id, g.x0, g.y0, g.x1, g.y1, 0.9) for g in truth]
    report = full_report(dets[:1], truth, {"a": IMAGES["a"]}, NAMES)
    assert report["sizes"]["large"]["per_class"]["crack"]["AP50"] == pytest.approx(1.0)
    assert report["sizes"]["small"]["per_class"]["crack"]["AP50"] == 0.0  # missed
    assert "crack" not in report["sizes"]["medium"]["per_class"]  # nothing to find there
    assert report["mAP50"] == pytest.approx(51 / 101)  # recall 0.5 at precision 1: 51 of 101 points


def test_size_buckets_use_the_reference_resolution_not_the_original() -> None:
    wide = {"n": ImageInfo("n", 4040, 2035, "Norway")}
    box = gt("n", 0, 0.5, 0.5, 0.52, 0.53)  # 81x61 px originally, 13x10 px at 640
    report = full_report([Box("n", 0, 0.5, 0.5, 0.52, 0.53, 0.9)], [box], wide, NAMES)
    assert report["sizes"]["small"]["per_class"]["crack"]["objects"] == 1
    assert "crack" not in report["sizes"]["medium"]["per_class"]


def test_per_country_results() -> None:
    dets = [Box(g.image, g.class_id, g.x0, g.y0, g.x1, g.y1, 0.9) for g in GT if g.image == "a"]
    report = full_report(dets, GT, IMAGES, NAMES)
    assert report["countries"]["Japan"]["mAP50"] == pytest.approx(1.0)
    assert report["countries"]["Norway"]["mAP50"] == 0.0
    assert report["countries"]["Norway"]["images"] == 1


def test_max_detections_per_image_are_the_best_scored() -> None:
    noise = [det("a", 1, 0.0, 0.0, 0.05, 0.05, 0.5) for _ in range(10)]
    hit = det("a", 1, 0.5, 0.5, 0.7, 0.7, 0.1)
    assert evaluate([*noise, hit], [GT[1]], IMAGES, NAMES, max_detections=5)["mAP50"] == 0.0
    assert evaluate([*noise, hit], [GT[1]], IMAGES, NAMES, max_detections=11)["mAP50"] > 0


def test_average_precision_sampling_matches_coco() -> None:
    precision = np.array([1.0, 0.5, 2 / 3])
    recall = np.array([0.5, 0.5, 1.0])
    assert _average_precision(precision, recall) == pytest.approx((51 + 50 * 2 / 3) / 101)
    assert _average_precision(np.zeros(0), np.zeros(0)) == 0.0
