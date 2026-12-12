"""Stand-ins for Ultralytics and MLflow, faithful to the behaviour the training code relies on.

`FakeYOLO` follows the real training loop (ultralytics/engine/trainer.py, 8.4):

* callbacks fire in the real order, and the trainer's list also holds Ultralytics' own
  MLflow callbacks (which must never run);
* each epoch: ``on_train_epoch_end`` -> validation -> ``last.pt``/``best.pt`` written
  -> ``on_fit_epoch_end``; ``best.pt`` is written when ``fitness == best_fitness``;
* after the loop, ``final_eval`` strips the optimizer from the checkpoints (so they can no
  longer be resumed) and fires ``on_fit_epoch_end`` again with ``epoch + 1``;
* ``resume=True`` restores every learning setting from the checkpoint and only accepts
  the overrides Ultralytics allows.

Checkpoints are small JSON files; `json_resumable` reads them like
``checkpoint_is_resumable`` reads the real ones.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .builders import NAMES

TRAIN_KEYS = {
    "epochs", "patience", "imgsz", "batch", "optimizer", "lr0", "lrf", "momentum",
    "weight_decay", "warmup_epochs", "cos_lr", "close_mosaic", "seed", "deterministic",
    "amp", "plots", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "perspective", "flipud", "fliplr", "mosaic", "mixup", "copy_paste", "cls_pw",
}  # fmt: skip
MACHINE_KEYS = {"data", "device", "workers", "save_dir", "augmentations", "cache"}
RESUME_ALLOWED = {"imgsz", "batch", "device", "close_mosaic", "augmentations", "workers",
                  "patience", "time", "plots", "save_dir"}  # fmt: skip


def json_resumable(path: Path) -> bool:
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    return checkpoint["optimizer"] is not None and checkpoint["epoch"] >= 0


def ultralytics_mlflow_callback(calls: list[str]) -> Callable[[Any], None]:
    def on_fit_epoch_end(trainer: Any) -> None:
        calls.append("ultralytics-mlflow")

    on_fit_epoch_end.__module__ = "ultralytics.utils.callbacks.mlflow"
    return on_fit_epoch_end


@dataclass
class World:
    """Knobs and records shared by every FakeYOLO created in one test."""

    fitness: list[float] = field(default_factory=lambda: [0.10, 0.30, 0.20, 0.25, 0.40])
    epoch_seconds: float = 2.0
    interrupt_at_epoch: int | None = None  # KeyboardInterrupt during this (1-based) epoch
    fail_at_epoch: int | None = None  # RuntimeError during this epoch
    fail_val: bool = False
    early_stop_at_epoch: int | None = None  # patience runs out after this (1-based) epoch
    deduplicate_lists: bool = False  # a hypothetical Ultralytics that drops repeated lines
    models: list[FakeYOLO] = field(default_factory=list)
    train_calls: list[dict[str, Any]] = field(default_factory=list)
    val_calls: list[dict[str, Any]] = field(default_factory=list)
    events: list[tuple[str, int]] = field(default_factory=list)
    ultralytics_mlflow_calls: list[str] = field(default_factory=list)

    def factory(self, weights: str) -> FakeYOLO:
        model = FakeYOLO(weights, self)
        self.models.append(model)
        return model


@dataclass
class FakeDataset:
    images: list[str]

    def __len__(self) -> int:
        return len(self.images)


@dataclass
class FakeLoader:
    dataset: FakeDataset


def load_train_images(data_yaml: str, deduplicate: bool) -> list[str]:
    """What ``BaseDataset.get_img_files`` reads: every line of a list, or a folder's images."""
    spec = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    train = Path(spec["train"])
    if not train.is_absolute():
        train = Path(data_yaml).parent / train
    if train.is_file():
        images = [line for line in train.read_text(encoding="utf-8").splitlines() if line]
    else:
        images = sorted(str(p) for p in train.glob("*.jpg"))
    return sorted(set(images)) if deduplicate else sorted(images)


class FakeTrainer:
    def __init__(self, callbacks: dict[str, list[Callable[[Any], None]]]) -> None:
        self.callbacks = callbacks
        self.train_loader: FakeLoader | None = None
        self.epoch = 0
        self.epochs = 0
        self.stop = False
        self.tloss: list[float] | None = None
        self.lr: dict[str, float] = {}
        self.metrics: dict[str, float] = {}
        self.fitness: float | None = None
        self.best_fitness: float | None = None
        self.epoch_time: float | None = None

    def run_callbacks(self, event: str) -> None:
        for callback in self.callbacks.get(event, []):
            callback(self)

    def label_loss_items(self, loss: list[float], prefix: str = "train") -> dict[str, float]:
        return {
            f"{prefix}/{k}": v
            for k, v in zip(("box_loss", "cls_loss", "dfl_loss"), loss, strict=True)
        }


class FakeYOLO:
    def __init__(self, weights: str, world: World) -> None:
        self.weights = Path(weights)
        self.world = world
        self.callbacks: dict[str, list[Callable[[Any], None]]] = defaultdict(list)

    def add_callback(self, event: str, callback: Callable[[Any], None]) -> None:
        self.callbacks[event].append(callback)

    def info(self, verbose: bool = True) -> tuple[int, int, int, float] | None:
        return (100, 2_600_000, 2_600_000, 6.5) if verbose else None

    # ------------------------------------------------------------------ training
    def train(self, **kwargs: Any) -> None:
        self.world.train_calls.append(dict(kwargs))
        unknown = set(kwargs) - TRAIN_KEYS - MACHINE_KEYS - {"resume"}
        if unknown:
            raise SyntaxError(f"{sorted(unknown)} are not valid YOLO arguments")
        if kwargs.get("resume"):
            checkpoint = json.loads(self.weights.read_text(encoding="utf-8"))
            if not json_resumable(self.weights):
                raise AssertionError("Ultralytics would silently start a NEW training here")
            ignored = set(kwargs) - RESUME_ALLOWED - {"resume", "data"}
            if ignored:
                raise AssertionError(f"resume ignores {sorted(ignored)}")
            args = {**checkpoint["train_args"], **kwargs}
            start, best = checkpoint["epoch"] + 1, checkpoint["best_fitness"]
        else:
            args, start, best = dict(kwargs), 0, None

        save_dir = Path(args["save_dir"])
        weights = save_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        (save_dir / "args.yaml").write_text(json.dumps(args, default=str), encoding="utf-8")

        callbacks = {event: list(cbs) for event, cbs in self.callbacks.items()}
        callbacks.setdefault("on_fit_epoch_end", []).append(
            ultralytics_mlflow_callback(self.world.ultralytics_mlflow_calls)
        )
        trainer = FakeTrainer(callbacks)
        trainer.epochs, trainer.best_fitness = args["epochs"], best
        images = load_train_images(str(args["data"]), self.world.deduplicate_lists)
        trainer.train_loader = FakeLoader(FakeDataset(images))

        def fire(event: str) -> None:
            self.world.events.append((event, trainer.epoch))
            trainer.run_callbacks(event)

        fire("on_pretrain_routine_start")
        fire("on_pretrain_routine_end")
        fire("on_train_start")
        for epoch in range(start, trainer.epochs):
            trainer.epoch = epoch
            fire("on_train_epoch_start")
            if self.world.interrupt_at_epoch == epoch + 1:
                raise KeyboardInterrupt
            if self.world.fail_at_epoch == epoch + 1:
                raise RuntimeError("CUDA out of memory")
            trainer.tloss = [1.5 - 0.1 * epoch, 2.0 - 0.1 * epoch, 1.2]
            trainer.lr = {f"lr/pg{i}": 0.01 / (epoch + 1) for i in range(3)}
            fire("on_train_epoch_end")

            fitness = self.world.fitness[epoch]
            trainer.metrics = metrics_for(fitness)
            trainer.fitness = fitness
            if trainer.best_fitness is None or trainer.best_fitness < fitness:
                trainer.best_fitness = fitness
            trainer.stop = (
                epoch + 1 >= trainer.epochs or self.world.early_stop_at_epoch == epoch + 1
            )
            _append_results(save_dir / "results.csv", epoch, trainer.metrics)
            checkpoint = {"epoch": epoch, "optimizer": "sgd-state", "train_args": args}
            checkpoint["best_fitness"] = trainer.best_fitness
            (weights / "last.pt").write_text(json.dumps(checkpoint), encoding="utf-8")
            if trainer.best_fitness == trainer.fitness:
                (weights / "best.pt").write_text(json.dumps(checkpoint), encoding="utf-8")
            fire("on_model_save")
            trainer.epoch_time = self.world.epoch_seconds
            fire("on_fit_epoch_end")
            if trainer.stop:
                break

        for name in ("last.pt", "best.pt"):  # final_eval: strip_optimizer
            path = weights / name
            stripped = {**json.loads(path.read_text(encoding="utf-8")), "optimizer": None}
            path.write_text(json.dumps({**stripped, "epoch": -1}), encoding="utf-8")
        trainer.metrics = metrics_for(trainer.best_fitness or 0.0)
        trainer.epoch += 1
        fire("on_fit_epoch_end")
        trainer.epoch -= 1
        (save_dir / "results.png").write_bytes(b"\x89PNG fake plot")
        fire("on_train_end")

    # ------------------------------------------------------------------ validation
    def val(self, **kwargs: Any) -> FakeDetMetrics:
        self.world.val_calls.append(dict(kwargs, weights=str(self.weights)))
        if self.world.fail_val:
            raise RuntimeError("validation crashed")
        save_dir = Path(kwargs["save_dir"])
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "confusion_matrix.png").write_bytes(b"\x89PNG fake matrix")
        return FakeDetMetrics(save_dir)


def metrics_for(fitness: float) -> dict[str, float]:
    return {
        "metrics/precision(B)": 0.5,
        "metrics/recall(B)": 0.4,
        "metrics/mAP50(B)": min(1.0, fitness + 0.2),
        "metrics/mAP50-95(B)": fitness,
        "val/box_loss": 1.1,
    }


def _append_results(path: Path, epoch: int, metrics: Mapping[str, float]) -> None:
    columns = ["epoch", *metrics]
    if not path.exists():
        path.write_text(",".join(columns) + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(",".join([str(epoch + 1), *(str(v) for v in metrics.values())]) + "\n")


class FakeBox:
    """Per-class arrays are indexed by position in ``ap_class_index`` (here: D10 absent)."""

    def __init__(self) -> None:
        self.ap_class_index = [0, 2, 3]
        self.p = [0.50, 0.60, 0.70]
        self.r = [0.40, 0.50, 0.60]
        self.f1 = [0.444, 0.545, 0.646]
        self.ap50 = [0.30, 0.40, 0.50]
        self.ap = [0.10, 0.20, 0.30]
        self.mp, self.mr, self.map50, self.map = 0.60, 0.50, 0.40, 0.20


class FakeDetMetrics:
    def __init__(self, save_dir: Path | None) -> None:
        self.box = FakeBox()
        self.names = dict(NAMES)
        self.nt_per_class = [7, 0, 4, 2]
        self.speed = {"preprocess": 1.0, "inference": 6.0, "loss": 50.0, "postprocess": 3.0}
        self.save_dir = save_dir


# --------------------------------------------------------------------------- tracker
@dataclass
class FakeRun:
    run_id: str
    name: str
    tags: dict[str, str]
    params: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    status: str = "RUNNING"
    syncs: int = 0

    def steps(self, key: str) -> list[int]:
        return [step for step, _ in self.metrics.get(key, [])]

    def last(self, key: str) -> float:
        return self.metrics[key][-1][1]


class FakeStore:
    """A persistent tracking store shared by the trackers opened during one test."""

    def __init__(self) -> None:
        self.runs: dict[str, FakeRun] = {}
        self._ids = itertools.count(1)
        self.opened: list[str | None] = []

    def open(self, settings: Any, run_name: str, tags: Mapping[str, str], run_id: str | None = None) -> FakeTracker:  # fmt: skip
        self.opened.append(run_id)
        if run_id is not None and run_id in self.runs:
            self.runs[run_id].status = "RUNNING"
            return FakeTracker(self.runs[run_id])
        new_id = f"run{next(self._ids)}"
        self.runs[new_id] = FakeRun(new_id, run_name, dict(tags))
        return FakeTracker(self.runs[new_id])

    def lose(self, run_id: str) -> None:
        del self.runs[run_id]


class FakeTracker:
    def __init__(self, run: FakeRun) -> None:
        self.run = run
        self.run_id = run.run_id

    def log_params(self, params: Mapping[str, str]) -> None:
        for key, value in params.items():
            old = self.run.params.get(key)
            if old is not None and old != str(value):  # MLflow refuses to change a param
                raise ValueError(f"param {key} changed: {old!r} -> {value!r}")
            self.run.params[key] = str(value)

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        for key, value in metrics.items():
            assert isinstance(value, float) and math.isfinite(value), (key, value)
            self.run.metrics.setdefault(key, []).append((step or 0, value))

    def set_tags(self, tags: Mapping[str, str]) -> None:
        self.run.tags.update({k: str(v) for k, v in tags.items()})

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        assert Path(path).is_file(), path
        self.run.artifacts.append(f"{artifact_path}/{Path(path).name}")

    def sync(self) -> None:
        self.run.syncs += 1

    def finish(self, status: str) -> None:
        self.run.status = status
