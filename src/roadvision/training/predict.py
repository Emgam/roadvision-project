"""Inference on whole images and sliced inference over tiles, in original-image coordinates.

Sliced inference reuses the *same windows* the model was trained on: the ``tile`` stage
keeps every validation and test tile (no empty-tile filtering there), so a tiled image is
predicted tile by tile, each detection is shifted by its window's offset, and detections of
one object seen by two overlapping tiles are merged:

* Ultralytics' own NMS has already run inside each tile (IoU 0.7);
* across tiles, a detection is merged into a higher-scoring one of the same class from
  ANOTHER tile when their intersection covers at least ``merge_ios`` of the smaller box
  (intersection over smaller: a partial detection at a tile border lies almost entirely
  inside the full detection from the neighbouring tile, so its IoU is low but its IoS ~1);
* the merged box is the union of the merged boxes with the highest score (greedy
  non-maximum *merging*, as in SAHI's ``GREEDYNMM``), so an object larger than one tile,
  seen as two partial boxes, becomes one full box again.

SAHI is not used: it would cut its own windows at inference time, which would not be the
windows the model was trained on, and it does nothing for training.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Prediction:
    """Detections of one image in its own pixel coordinates."""

    xyxy: np.ndarray  # (n, 4) float
    cls: np.ndarray  # (n,) int
    conf: np.ndarray  # (n,) float
    width: int
    height: int


Predictor = Callable[[Sequence[Path]], Iterator[Prediction]]


def ultralytics_predictor(  # pragma: no cover - needs torch and a checkpoint
    model: Any,
    *,
    imgsz: int,
    device: str | None,
    batch: int,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 300,
) -> Predictor:
    """Ultralytics' validation settings (conf 0.001, IoU 0.7, 300 detections)."""

    def predict(paths: Sequence[Path]) -> Iterator[Prediction]:
        for start in range(0, len(paths), 64):
            chunk = [str(p) for p in paths[start : start + 64]]
            kwargs: dict[str, Any] = {
                "source": chunk, "imgsz": imgsz, "conf": conf, "iou": iou, "max_det": max_det,
                "batch": batch, "verbose": False, "stream": True,
            }  # fmt: skip
            if device:
                kwargs["device"] = device
            for result in model.predict(**kwargs):
                boxes = result.boxes
                height, width = result.orig_shape
                yield Prediction(
                    boxes.xyxy.cpu().numpy().astype(float),
                    boxes.cls.cpu().numpy().astype(int),
                    boxes.conf.cpu().numpy().astype(float),
                    int(width),
                    int(height),
                )

    return predict


@dataclass(frozen=True)
class TileWindow:
    image: Path
    x0: int
    y0: int


def merge_tiles(
    boxes: np.ndarray, classes: np.ndarray, scores: np.ndarray, tiles: np.ndarray, merge_ios: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy non-maximum merging across tiles (see the module docstring)."""
    order = np.argsort(-scores, kind="stable")
    used = np.zeros(len(boxes), dtype=bool)
    out_boxes, out_classes, out_scores = [], [], []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in order:
        if used[i]:
            continue
        used[i] = True
        merged = boxes[i].copy()
        for j in order:
            if used[j] or classes[j] != classes[i] or tiles[j] == tiles[i]:
                continue
            w = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            h = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            if w <= 0 or h <= 0:
                continue
            smaller = min(areas[i], areas[j])
            if smaller > 0 and w * h / smaller >= merge_ios:
                used[j] = True
                merged[:2] = np.minimum(merged[:2], boxes[j, :2])
                merged[2:] = np.maximum(merged[2:], boxes[j, 2:])
        out_boxes.append(merged)
        out_classes.append(classes[i])
        out_scores.append(scores[i])
    if not out_boxes:
        return np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0)
    return np.array(out_boxes), np.array(out_classes, dtype=int), np.array(out_scores)


def sliced_prediction(
    windows: Sequence[TileWindow],
    predictions: Sequence[Prediction],
    scaled_size: tuple[int, int],
    merge_ios: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tile predictions -> normalised ``x0, y0, x1, y1`` boxes of the whole image."""
    all_boxes, all_classes, all_scores, all_tiles = [], [], [], []
    for index, (window, prediction) in enumerate(zip(windows, predictions, strict=True)):
        if not len(prediction.cls):
            continue
        shifted = prediction.xyxy + np.array([window.x0, window.y0, window.x0, window.y0])
        all_boxes.append(shifted)
        all_classes.append(prediction.cls)
        all_scores.append(prediction.conf)
        all_tiles.append(np.full(len(prediction.cls), index))
    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0)
    boxes, classes, scores = merge_tiles(
        np.concatenate(all_boxes), np.concatenate(all_classes), np.concatenate(all_scores),
        np.concatenate(all_tiles), merge_ios,
    )  # fmt: skip
    width, height = scaled_size
    normalised = boxes / np.array([width, height, width, height])
    return np.clip(normalised, 0.0, 1.0), classes, scores
