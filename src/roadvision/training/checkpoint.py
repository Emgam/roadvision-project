"""``roadvision-train checkpoint``: prepare a finished run's model for DVC.

Weights are never committed to Git. A selected model goes to
``models/checkpoints/<experiment>/`` and is versioned with DVC, on any machine
(PC, Colab):

    roadvision-train checkpoint --config configs/train/E1_yolo11n_640_rfs.yaml
    dvc add models/checkpoints/E1_yolo11n_640_rfs
    dvc push models/checkpoints/E1_yolo11n_640_rfs.dvc
    git add models/checkpoints/E1_yolo11n_640_rfs.dvc

Afterwards ``dvc pull models/checkpoints/E1_yolo11n_640_rfs.dvc`` restores exactly these
bytes anywhere. Each experiment gets its own pointer file, so checkpoints published on
different machines never conflict.

The folder holds:

* ``best.pt``: the best validation checkpoint, the one every metric refers to;
* ``model.json``: what is needed to trust and reproduce it. That is the SHA-256 of the
  weights, the classes, the input size, the best epoch, the MLflow run ID, the git commit
  the run started with, the config file and its SHA-256, the seed, the dataset version
  (DVC and manifest hashes, mode, split) and the validation metrics;
* copies of the run's ``metrics.json``, ``dataset.json``, ``environment.json`` (package
  versions, GPU) and, if evaluated, ``coco_<split>.json`` (whole-image metrics).

The content is deterministic (no timestamps), so publishing the same run twice gives
the same DVC hash.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from roadvision.training.config import config_sha256, load_train_config
from roadvision.utils.paths import resolve_path, write_text_lf
from roadvision.utils.settings import Settings

CHECKPOINTS_DIR = Path("models") / "checkpoints"
METADATA_NAME = "model.json"
COPIED = ("metrics.json", "dataset.json", "environment.json")


class CheckpointError(RuntimeError):
    """The run cannot be published (not finished, weights missing, ...)."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def publish_checkpoint(config_path: Path, settings: Settings) -> Path:
    """Copy the run's ``best.pt`` and its records to ``models/checkpoints/<experiment>/``."""
    root = settings.project_root
    config_path = resolve_path(config_path, root)
    config = load_train_config(config_path, root)
    name = config.experiment.name
    run_dir = settings.runs_path / name
    state = _read(run_dir / "roadvision_run.json")
    metrics = _read(run_dir / "metrics.json")
    weights = run_dir / "weights" / "best.pt"
    if state is None or state.get("status") != "finished" or metrics is None:
        raise CheckpointError(
            f"{name} is not finished (no metrics.json in {run_dir}): train it first"
        )
    if not weights.is_file():
        raise CheckpointError(f"{weights} not found")
    if state.get("config_sha256") != config_sha256(config_path):
        raise CheckpointError(
            f"{config_path.name} changed since {name} was trained: the checkpoint would be "
            "described by another config"
        )

    out = root / CHECKPOINTS_DIR / name
    if out.exists():
        shutil.rmtree(out)  # rebuilt from the run folder, never mixed with older files
    out.mkdir(parents=True)
    shutil.copyfile(weights, out / "best.pt")
    for file_name in COPIED:
        if (run_dir / file_name).is_file():
            shutil.copyfile(run_dir / file_name, out / file_name)
    whole_image = {}
    for split in ("val", "test"):
        coco = run_dir / f"coco_{split}" / "metrics.json"
        if coco.is_file():
            shutil.copyfile(coco, out / f"coco_{split}.json")
            report = _read(coco) or {}
            whole_image[split] = {k: report.get(k) for k in ("mAP50", "mAP50-95")}

    dataset = _read(run_dir / "dataset.json") or {}
    training = metrics.get("training") or {}
    metadata = {
        "experiment": config.experiment.model_dump(),
        "weights": "best.pt",
        "weights_sha256": _sha256(out / "best.pt"),
        "weights_bytes": (out / "best.pt").stat().st_size,
        "base_model": config.model.weights,
        "imgsz": config.train.imgsz,
        "classes": dataset.get("names"),
        "best_epoch": training.get("best_epoch") or state.get("best_epoch") or None,
        "epochs_trained": training.get("epochs_trained", state.get("epochs_done")),
        "stopping_reason": training.get("stopping_reason") or state.get("stopping_reason"),
        "mlflow_run_id": metrics.get("mlflow_run_id") or state.get("mlflow_run_id"),
        "git_commit": state.get("git_commit") or "unknown (see the MLflow param code.git_commit)",
        "config_file": (
            config_path.relative_to(root).as_posix()
            if config_path.is_relative_to(root)
            else config_path.name
        ),
        "config_sha256": state.get("config_sha256"),
        "seed": config.train.seed,
        "dataset": metrics.get("dataset"),
        "validation": metrics.get("overall"),
        "whole_image": whole_image or None,
    }
    write_text_lf(out / METADATA_NAME, json.dumps(metadata, indent=2) + "\n")
    return out
