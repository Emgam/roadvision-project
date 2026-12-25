"""``roadvision-train evaluate``: score a trained experiment on whole original images.

Every experiment is scored the same way, whatever it was trained on: the ground truth is
the converted dataset's labels of one split (val by default; test only for the final
model), predictions come from the run's ``best.pt`` (the best validation checkpoint), whole
images are predicted at the experiment's ``imgsz``, and images that the experiment's tiled
dataset cut into tiles are predicted tile by tile and merged (:mod:`.predict`). Metrics
come from :mod:`.coco_eval`: overall, per class (AP50, AP50-95, precision, recall,
objects), per COCO size bucket and per country, plus the measured inference time.

Results go to ``<run>/coco_<split>/metrics.json`` and, as ``coco/<split>/...`` metrics, to
the run's MLflow record. Nothing is written when anything is missing: a model that has not
been trained yet stays "Pending" in ``roadvision-train report``.

Earlier results are never replaced silently: when the target ``metrics.json`` exists, the
evaluation stops before predicting anything, unless ``overwrite`` is set. A ``label`` scores
the same model again *beside* its recorded results (``coco_<split>_<label>``), e.g. to score
several experiments with exactly the same code and machine before comparing them; with
``track=False`` the MLflow record of that run is left as it is.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roadvision.data.analysis import read_dataset
from roadvision.data.protocols import load_assignment
from roadvision.training.coco_eval import Box, ImageInfo, full_report
from roadvision.training.config import TrainConfig, load_train_config
from roadvision.training.dataset import describe_dataset
from roadvision.training.predict import Predictor, TileWindow, sliced_prediction
from roadvision.training.tracking import MlflowTracker, Tracker
from roadvision.utils.config import load_data_config
from roadvision.utils.log import get_logger
from roadvision.utils.paths import resolve_path, write_text_lf
from roadvision.utils.settings import Settings

logger = get_logger(__name__)

PredictorFactory = Callable[[Path, TrainConfig], Predictor]
TrackerFactory = Callable[..., Tracker]
LABEL_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")


class EvaluationError(RuntimeError):
    """The experiment cannot be evaluated (not trained, data missing, ...)."""


@dataclass(frozen=True)
class EvaluationOutcome:
    metrics_file: Path
    report: dict[str, Any]


@dataclass(frozen=True)
class SplitTruth:
    """The ground truth every model of one split is scored against."""

    dataset: Any  # roadvision.training.dataset.DatasetInfo
    split_id: str
    stems: list[str]  # images of the split, in manifest order
    infos: dict[str, ImageInfo]
    truth: list[Box]
    image_paths: dict[str, Path]


def result_folder(split: str, variant: str | None = None, label: str | None = None) -> str:
    """``coco_<split>[_<variant>][_<label>]``: where an evaluation's files go in its run."""
    return "_".join(["coco", split, *(part for part in (variant, label) if part)])


def check_label(label: str | None) -> None:
    if label is not None and not LABEL_PATTERN.match(label):
        raise EvaluationError(f"label {label!r}: use letters, digits and underscores only")


def load_split_truth(config: TrainConfig, settings: Settings, split: str) -> SplitTruth:
    """Images and converted labels of `split` (of the experiment's split protocol, if any)."""
    root = settings.project_root
    dataset = describe_dataset(resolve_path(config.data.dataset, root), root)
    data_config = load_data_config(settings=settings)
    split_of = None
    split_id = data_config.split_id
    if config.data.split_protocol:
        directory = Path(data_config.protocols_dir) / config.data.split_protocol
        split_of = {r["stem"]: r["split"] for r in load_assignment(directory)}
        split_id = data_config.protocol_split_id(config.data.split_protocol)
    images, problems = read_dataset(dataset.root, len(dataset.names))
    if problems:
        raise EvaluationError(f"label problems in {dataset.root}: {problems[0]}")
    chosen = [i for i in images if (split_of[i.stem] if split_of else i.split) == split]
    if not chosen:
        raise EvaluationError(f"no {split} images")
    infos = {i.stem: ImageInfo(i.stem, i.width, i.height, i.country) for i in chosen}
    truth = [
        Box(i.stem, b.class_id, b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2)
        for i in chosen
        for b in i.boxes
    ]
    paths = {i.stem: dataset.root / i.image for i in chosen}
    return SplitTruth(dataset, split_id, [i.stem for i in chosen], infos, truth, paths)


def default_predictor_factory(
    device: str | None, batch: int | None
) -> PredictorFactory:  # pragma: no cover - needs torch
    from roadvision.training.predict import ultralytics_predictor

    def factory(weights: Path, config: TrainConfig) -> Predictor:
        from ultralytics import YOLO

        return ultralytics_predictor(
            YOLO(str(weights)), imgsz=config.train.imgsz, device=device,
            batch=batch or config.train.batch,
        )  # fmt: skip

    return factory


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def evaluate_experiment(
    config_path: Path,
    settings: Settings,
    *,
    split: str = "val",
    predictor_factory: PredictorFactory,
    tracker_factory: TrackerFactory = MlflowTracker.open,
    save_predictions: bool = False,
    merge_ios: float = 0.5,
    size_reference: int = 640,
    variant: str | None = None,
    label: str | None = None,
    track: bool = True,
    overwrite: bool = False,
) -> EvaluationOutcome:
    """Score `best.pt` (or, with `variant`, another form of it such as its ONNX export:
    results then go to ``coco_<split>_<variant>`` and ``coco_<variant>/<split>/...``).

    `label` adds a suffix to both (``coco_<split>[_<variant>]_<label>``) so the model can be
    scored again without touching its recorded results; `track=False` writes files only;
    `overwrite` allows replacing an existing ``metrics.json`` (refused by default)."""
    check_label(label)
    root = settings.project_root
    config_path = resolve_path(config_path, root)
    config = load_train_config(config_path, root)
    run_dir = settings.runs_path / config.experiment.name
    weights = run_dir / "weights" / "best.pt"
    state_file = run_dir / "roadvision_run.json"
    if not weights.is_file() or not state_file.is_file():
        raise EvaluationError(
            f"{config.experiment.name} has no trained weights ({weights}): train it first"
        )
    state = json.loads(state_file.read_text(encoding="utf-8"))
    if state.get("status") not in ("trained", "finished"):
        raise EvaluationError(
            f"{config.experiment.name} is still {state.get('status')}: finish training first"
        )
    folder = result_folder(split, variant, label)
    out = run_dir / folder
    if (out / "metrics.json").is_file() and not overwrite:
        raise EvaluationError(
            f"{out / 'metrics.json'} already exists and is kept: score beside it with "
            "--label NAME, or replace it with --overwrite"
        )
    ground = load_split_truth(config, settings, split)
    dataset, split_id, infos, truth = ground.dataset, ground.split_id, ground.infos, ground.truth
    stems = ground.stems

    tiled: dict[str, tuple[int, int]] = {}
    windows: dict[str, list[TileWindow]] = defaultdict(list)
    if config.data.tiles is not None:
        tiles_root = resolve_path(config.data.tiles, root)
        for row in _rows(tiles_root / "sources.csv"):
            if row["tiled"] == "true" and row["stem"] in infos:
                tiled[row["stem"]] = (int(row["scaled_width"]), int(row["scaled_height"]))
                if int(row["tiles_kept"]) != int(row["windows"]):
                    raise EvaluationError(f"{row['stem']}: tiles missing for sliced inference")
        for row in _rows(tiles_root / "manifest.csv"):
            if row["source_stem"] in tiled:
                windows[row["source_stem"]].append(
                    TileWindow(tiles_root / row["image"], int(row["x0"]), int(row["y0"]))
                )

    predictor = predictor_factory(weights, config)
    detections: list[Box] = []
    whole = [stem for stem in stems if stem not in tiled]
    started = time.perf_counter()
    for stem, prediction in zip(whole, predictor([ground.image_paths[s] for s in whole]), strict=True):  # fmt: skip
        scale = np.array([prediction.width, prediction.height] * 2, dtype=float)
        for xyxy, c, s in zip(
            prediction.xyxy / scale, prediction.cls, prediction.conf, strict=True
        ):
            x0, y0, x1, y1 = (float(v) for v in np.clip(xyxy, 0, 1))
            detections.append(Box(stem, int(c), x0, y0, x1, y1, float(s)))
    whole_seconds = time.perf_counter() - started
    started = time.perf_counter()
    sliced = sorted(tiled)
    flat = [w for stem in sliced for w in windows[stem]]
    predicted = iter(list(predictor([w.image for w in flat])))  # one batched pass
    for stem in sliced:
        tile_list = windows[stem]
        predictions = [next(predicted) for _ in tile_list]
        boxes, classes, scores = sliced_prediction(tile_list, predictions, tiled[stem], merge_ios)
        for xyxy, c, s in zip(boxes, classes, scores, strict=True):
            x0, y0, x1, y1 = (float(v) for v in xyxy)
            detections.append(Box(stem, int(c), x0, y0, x1, y1, float(s)))
    sliced_seconds = time.perf_counter() - started

    report = full_report(detections, truth, infos, dataset.names, size_reference)
    n_whole, n_tiled = len(whole), len(tiled)
    report.update(
        {
            "experiment": config.experiment.model_dump(),
            "split": split,
            "split_id": split_id,
            "weights": "best.pt",
            "variant": variant,
            "label": label,
            "best_epoch": state.get("best_epoch") or None,
            "images": len(stems),
            "whole_images": n_whole,
            "sliced_images": n_tiled,
            "tiles_predicted": sum(len(windows[s]) for s in tiled),
            "merge_ios": merge_ios if n_tiled else None,
            "detections": len(detections),
            "latency_ms_per_image": 1000 * (whole_seconds + sliced_seconds) / len(stems),
            "latency_ms_whole_image": 1000 * whole_seconds / n_whole if n_whole else None,
            "latency_ms_sliced_image": 1000 * sliced_seconds / n_tiled if n_tiled else None,
            "dataset": {"manifest_md5": dataset.manifest_md5, "dvc_md5": dataset.dvc_md5},
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    metrics_file = out / "metrics.json"
    write_text_lf(metrics_file, json.dumps(report, indent=2) + "\n")
    if save_predictions:
        with gzip.open(out / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["image", "class_id", "x0", "y0", "x1", "y1", "score"])
            for d in detections:
                writer.writerow([d.image, d.class_id, f"{d.x0:.6f}", f"{d.y0:.6f}", f"{d.x1:.6f}", f"{d.y1:.6f}", f"{d.score:.5f}"])  # fmt: skip

    if track:
        tracker = tracker_factory(
            settings=settings,
            run_name=config.experiment.name,
            tags={"experiment_id": config.experiment.id},
            run_id=state.get("mlflow_run_id"),
        )
        if tracker.run_id != state.get("mlflow_run_id"):
            tracker.set_tags({"evaluates_run": str(state.get("mlflow_run_id"))})
        tracker.log_metrics(tracking_metrics(report))
        tracker.log_artifact(metrics_file, f"evaluation/{folder}")
        tracker.finish("FINISHED")
    what = ", ".join(part for part in (variant, label) if part)
    logger.info(
        f"{config.experiment.name}{f' ({what})' if what else ''} on whole {split} images: mAP50 {report['mAP50']:.4f}, "
        f"mAP50-95 {report['mAP50-95']:.4f} ({n_tiled} images by sliced inference). "
        f"{metrics_file}"
    )
    return EvaluationOutcome(metrics_file, report)


def tracking_metrics(report: dict[str, Any]) -> dict[str, float]:
    parts = [p for p in (report.get("variant"), report.get("label")) if p]
    base = "_".join(["coco", *parts]) + f"/{report['split']}"
    metrics: dict[str, float] = {}

    def put(key: str, value: Any) -> None:
        if isinstance(value, (int, float)) and value is not None:
            metrics[key] = float(value)

    for key in ("mAP50", "mAP50-95", "precision", "recall", "latency_ms_per_image"):
        put(f"{base}/{key}", report.get(key))
    for name, values in report["per_class"].items():
        for key in ("AP50", "AP50-95", "precision", "recall", "objects"):
            put(f"{base}/{key}/{name}", values.get(key))
    for bucket, values in report["sizes"].items():
        put(f"{base}/size_{bucket}/mAP50", values.get("mAP50"))
        put(f"{base}/size_{bucket}/mAP50-95", values.get("mAP50-95"))
    for country, values in report["countries"].items():
        put(f"{base}/country_{country}/mAP50", values.get("mAP50"))
        put(f"{base}/country_{country}/mAP50-95", values.get("mAP50-95"))
    return metrics
