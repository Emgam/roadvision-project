"""Train one experiment end to end: dataset -> YOLO training -> evaluation -> MLflow.

A run folder (``<runs_dir>/<experiment name>``) holds Ultralytics' outputs and a small
state file, ``roadvision_run.json``, that makes re-running the same command safe:

==========  ===================================================================
state       what ``run`` does next
==========  ===================================================================
(none)      start a new training and a new MLflow run
running     resume from ``weights/last.pt`` into the same MLflow run (after a
            crash, a closed notebook, Ctrl+C or a ``--session-hours`` pause)
trained     training finished but evaluation did not: evaluate only
finished    refuse (use ``--restart`` to train again; the old folder is kept)
==========  ===================================================================

Ultralytics' own ``resume=True`` silently starts a *new* training when given a finished
checkpoint, so a finished training is never passed to it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from roadvision.training.callbacks import EpochLogger, EpochReport, TrainingPaused
from roadvision.training.config import TrainConfig, config_sha256, load_train_config
from roadvision.training.dataset import DatasetInfo, describe_dataset, make_subset
from roadvision.training.environment import code_version, environment_info, environment_params
from roadvision.training.evaluate import EvaluationResult, evaluate_weights
from roadvision.training.tracking import MlflowTracker, Tracker
from roadvision.utils.log import get_logger
from roadvision.utils.paths import rename_with_retry, resolve_path, write_text_lf
from roadvision.utils.settings import Settings

logger = get_logger(__name__)

STATE_FILE = "roadvision_run.json"
Status = Literal["running", "trained", "finished"]
ModelFactory = Callable[[str], Any]
TrackerFactory = Callable[..., Tracker]
ARTIFACT_SUFFIXES = {".png", ".jpg", ".csv", ".yaml", ".json"}


class TrainingError(RuntimeError):
    """The run cannot start or continue as requested."""


@dataclass
class RunState:
    experiment: str
    config_sha256: str
    mlflow_run_id: str
    status: Status
    epochs_done: int = 0
    best_epoch: int = 0
    train_seconds: float = 0.0
    sessions: int = 1

    @staticmethod
    def load(run_dir: Path) -> RunState | None:
        path = run_dir / STATE_FILE
        if not path.is_file():
            return None
        return RunState(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, run_dir: Path) -> None:
        write_text_lf(run_dir / STATE_FILE, json.dumps(asdict(self), indent=2) + "\n")


@dataclass(frozen=True)
class TrainOptions:
    """Choices about this machine and session; none of them changes what is learned."""

    device: str | None = None
    workers: int | None = None
    session_hours: float | None = None  # pause (resumable) before this budget runs out
    restart: bool = False

    def machine_args(self) -> dict[str, Any]:
        """Ultralytics arguments that are also accepted when resuming."""
        args: dict[str, Any] = {}
        if self.device is not None:
            args["device"] = self.device
        if self.workers is not None:
            args["workers"] = self.workers
        return args


@dataclass
class TrainingResult:
    run_dir: Path
    run_id: str
    evaluation: EvaluationResult
    metrics_file: Path


# --------------------------------------------------------------------------- defaults
def ultralytics_model(weights: str) -> Any:  # pragma: no cover - needs torch
    from ultralytics import YOLO

    return YOLO(weights)


def checkpoint_is_resumable(path: Path) -> bool:  # pragma: no cover - needs torch
    """A checkpoint can be resumed while it still carries optimizer state.

    Ultralytics strips the optimizer (and sets epoch = -1) once training has finished.
    """
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint.get("optimizer") is not None and checkpoint.get("epoch", -1) >= 0


def resolve_weights(name: str, project_root: Path) -> Path:
    """Pretrained weights live in models/pretrained (downloaded there when missing)."""
    candidate = Path(name)
    if candidate.is_absolute() or candidate.parent != Path("."):
        return resolve_path(candidate, project_root)
    return project_root / "models" / "pretrained" / name


def archive_run_dir(run_dir: Path) -> Path:
    stem = f"{run_dir.name}.old-{time.strftime('%Y%m%d-%H%M%S')}"
    target = run_dir.with_name(stem)
    suffix = 1
    while target.exists():  # two restarts within the same second
        suffix += 1
        target = run_dir.with_name(f"{stem}-{suffix}")
    rename_with_retry(run_dir, target)
    logger.info(f"kept the previous run folder as {target}")
    return target


# --------------------------------------------------------------------------- orchestration
def _plan(run_dir: Path, state: RunState | None, sha: str, options: TrainOptions, resumable: Callable[[Path], bool],) -> tuple[str, RunState | None]:  # fmt: skip
    """Decide between "fresh", "resume" and "evaluate"."""
    if options.restart and run_dir.exists():
        archive_run_dir(run_dir)
        return "fresh", None
    if state is None:
        if run_dir.exists():  # left over without a state file: keep it, start clean
            archive_run_dir(run_dir)
        return "fresh", None
    if state.config_sha256 != sha:
        raise TrainingError(
            f"the config changed since {run_dir.name} started. Use --restart to train again "
            "with the new config (the old run folder is kept), or restore the old config."
        )
    if state.status == "finished":
        raise TrainingError(
            f"{run_dir.name} has already finished (MLflow run {state.mlflow_run_id}). "
            "Use --restart to train it again."
        )
    if state.status == "trained":
        return "evaluate", state
    last = run_dir / "weights" / "last.pt"
    if not last.is_file():
        archive_run_dir(run_dir)
        return "fresh", None
    return ("resume" if resumable(last) else "evaluate"), state


def _log_start(tracker: Tracker, config: TrainConfig, config_path: Path, sha: str, dataset: DatasetInfo, project_root: Path, run_dir: Path,) -> None:  # fmt: skip
    code = code_version(project_root)
    env = environment_info()
    params = {**config.flat_params(), **dataset.params(), **environment_params(code, env)}
    params["config.file"] = config_path.name
    params["config.sha256"] = sha
    tracker.log_params(params)
    write_text_lf(run_dir / "dataset.json", json.dumps(dataset.to_dict(), indent=2) + "\n")
    write_text_lf(run_dir / "environment.json", json.dumps({"code": code, **env}, indent=2) + "\n")
    for path in (config_path, run_dir / "dataset.json", run_dir / "environment.json"):
        tracker.log_artifact(path, "setup")
    tracker.sync()


def _log_results(tracker: Tracker, run_dir: Path, evaluation: EvaluationResult, best: Path) -> None:
    tracker.log_artifact(best, "weights")
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.suffix in ARTIFACT_SUFFIXES and path.name != STATE_FILE:
            tracker.log_artifact(path, "training")
    if evaluation.save_dir and evaluation.save_dir.is_dir():
        for path in sorted(evaluation.save_dir.iterdir()):
            if path.is_file() and path.suffix in ARTIFACT_SUFFIXES:
                tracker.log_artifact(path, f"evaluation/{evaluation.split}")


def run_training(
    config_path: Path,
    settings: Settings,
    options: TrainOptions | None = None,
    *,
    model_factory: ModelFactory = ultralytics_model,
    tracker_factory: TrackerFactory = MlflowTracker.open,
    resumable: Callable[[Path], bool] = checkpoint_is_resumable,
) -> TrainingResult:
    options = options or TrainOptions()
    root = settings.project_root
    config_path = resolve_path(config_path, root)
    config = load_train_config(config_path, root)
    sha = config_sha256(config_path)
    dataset = describe_dataset(resolve_path(config.data.dataset, root), root)
    run_dir = settings.runs_path / config.experiment.name

    mode, state = _plan(run_dir, RunState.load(run_dir), sha, options, resumable)
    logger.info(f"{config.experiment.name}: {mode} ({run_dir})")
    run_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = dataset.yaml_path
    if config.data.subset is not None:  # deterministic, so identical when resuming
        data_yaml = make_subset(dataset, config.data.subset, config.train.seed, run_dir / "subset")

    tags = {
        "experiment_id": config.experiment.id,
        "description": config.experiment.description,
        "phase": "4",
    }
    tracker = tracker_factory(
        settings=settings,
        run_name=config.experiment.name,
        tags=tags,
        run_id=state.mlflow_run_id if state else None,
    )
    new_mlflow_run = state is None or tracker.run_id != state.mlflow_run_id
    if state is None:
        state = RunState(config.experiment.name, sha, tracker.run_id, "running")
    else:
        if new_mlflow_run:  # the store was lost (e.g. not mirrored): record the link
            tracker.set_tags({"continues_lost_run": state.mlflow_run_id})
            state.mlflow_run_id = tracker.run_id
        state.sessions += 1
    state.save(run_dir)
    if new_mlflow_run:
        _log_start(tracker, config, config_path, sha, dataset, root, run_dir)
    tracker.set_tags({"status": "running", "sessions": str(state.sessions)})

    if mode in ("fresh", "resume"):
        _train(mode, config, settings, options, run_dir, data_yaml, state, tracker, model_factory)

    try:
        evaluation, metrics_file = _evaluate(config, options, run_dir, data_yaml, dataset, state, tracker, model_factory)  # fmt: skip
    except KeyboardInterrupt:
        tracker.set_tags({"status": "interrupted"})
        tracker.finish("KILLED")  # training is done: running again only evaluates
        raise
    except Exception:
        tracker.set_tags({"status": "evaluation_failed"})
        tracker.finish("FAILED")
        raise

    state.status = "finished"
    state.save(run_dir)
    tracker.set_tags({"status": "finished"})
    tracker.finish("FINISHED")
    logger.info(
        f"{config.experiment.name}: val mAP50 {evaluation.overall['mAP50']:.4f}, "
        f"mAP50-95 {evaluation.overall['mAP50-95']:.4f} (MLflow run {tracker.run_id})"
    )
    return TrainingResult(run_dir, tracker.run_id, evaluation, metrics_file)


def _evaluate(config: TrainConfig, options: TrainOptions, run_dir: Path, data_yaml: Path, dataset: DatasetInfo, state: RunState, tracker: Tracker, model_factory: ModelFactory,) -> tuple[EvaluationResult, Path]:  # fmt: skip
    """Validate best.pt on the validation split; log the final metrics and the artifacts."""
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        best = run_dir / "weights" / "last.pt"
    if not best.is_file():
        raise TrainingError(f"no weights found in {run_dir / 'weights'}")

    evaluation = evaluate_weights(
        best,
        data_yaml,
        split="val",
        imgsz=config.train.imgsz,
        batch=config.train.batch,
        device=options.device,
        output_dir=run_dir / "eval_val",
        model_factory=model_factory,
    )
    evaluation.extra["training_duration_s"] = state.train_seconds
    evaluation.extra["epochs_trained"] = float(state.epochs_done)
    if state.best_epoch:
        evaluation.extra["best_epoch"] = float(state.best_epoch)
    tracker.log_metrics(evaluation.tracking_metrics())

    metrics_file = run_dir / "metrics.json"
    summary = {
        "experiment": config.experiment.model_dump(),
        "mlflow_run_id": tracker.run_id,
        "weights": best.name,
        "dataset": {"manifest_md5": dataset.manifest_md5, "dvc_md5": dataset.dvc_md5},
        **evaluation.to_dict(),
    }
    write_text_lf(metrics_file, json.dumps(summary, indent=2) + "\n")
    _log_results(tracker, run_dir, evaluation, best)
    return evaluation, metrics_file


def _train(mode: str, config: TrainConfig, settings: Settings, options: TrainOptions, run_dir: Path, data_yaml: Path, state: RunState, tracker: Tracker, model_factory: ModelFactory,) -> None:  # fmt: skip
    def on_epoch(report: EpochReport) -> None:
        state.epochs_done = report.epoch
        state.train_seconds += report.seconds
        if report.is_best:
            state.best_epoch = report.epoch
        state.save(run_dir)

    def on_train_end() -> None:
        state.status = "trained"
        state.save(run_dir)

    epoch_logger = EpochLogger(
        tracker,
        on_epoch=on_epoch,
        on_train_end=on_train_end,
        session_hours=options.session_hours,
    )
    args = config.ultralytics_args()
    if mode == "fresh":
        weights = resolve_weights(config.model.weights, settings.project_root)
        weights.parent.mkdir(parents=True, exist_ok=True)
        model = model_factory(str(weights))
        call = {"data": str(data_yaml), "save_dir": str(run_dir), **args}
    else:
        # Every learning setting comes from the checkpoint. `augmentations` (accepted on
        # resume) is passed again so Albumentations stays off whatever the checkpoint holds.
        model = model_factory(str(run_dir / "weights" / "last.pt"))
        call = {"resume": True, "data": str(data_yaml), "save_dir": str(run_dir)}
        if "augmentations" in args:
            call["augmentations"] = args["augmentations"]
    epoch_logger.attach(model)
    call.update(options.machine_args())
    try:
        model.train(**call)
    except TrainingPaused:
        tracker.set_tags({"status": "paused"})
        tracker.finish("KILLED")  # resumable: run the same command again
        raise
    except KeyboardInterrupt:
        tracker.set_tags({"status": "interrupted"})
        tracker.finish("KILLED")  # still resumable: run the same command again
        raise
    except Exception:
        tracker.set_tags({"status": "failed"})
        tracker.finish("FAILED")
        raise
    state.status = "trained"
    state.save(run_dir)
    tracker.set_tags({"ultralytics_mlflow_callbacks_removed": str(epoch_logger.removed_callbacks)})
