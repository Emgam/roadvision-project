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

from roadvision.data.protocols import load_assignment, protocol_problems
from roadvision.data.subset import (
    SELECTION_NAME,
    SUMMARY_NAME,
    SubsetError,
    file_sha256,
    load_subset,
)
from roadvision.data.tiling import tiles_problems
from roadvision.data.verify import manifest_checks, quick_problems
from roadvision.training.callbacks import (
    EpochLogger,
    EpochReport,
    TrainingPaused,
    cuda_memory_gb,
)
from roadvision.training.config import TrainConfig, config_sha256, load_train_config
from roadvision.training.dataset import (
    DatasetError,
    DatasetInfo,
    collect_entries,
    count_lines,
    describe_dataset,
    make_listed_dataset,
    make_subset,
    make_train_subset,
)
from roadvision.training.environment import code_version, environment_info, environment_params
from roadvision.training.evaluate import EvaluationResult, evaluate_weights
from roadvision.training.sampling import classes_in_label, repeat_factor_plan
from roadvision.training.tracking import MlflowTracker, Tracker
from roadvision.utils.config import load_data_config
from roadvision.utils.log import get_logger, log_to_file
from roadvision.utils.paths import rename_with_retry, resolve_path, write_text_lf
from roadvision.utils.settings import Settings

logger = get_logger(__name__)

STATE_FILE = "roadvision_run.json"
Status = Literal["running", "trained", "finished"]
ModelFactory = Callable[[str], Any]
TrackerFactory = Callable[..., Tracker]
ARTIFACT_SUFFIXES = {".png", ".jpg", ".csv", ".yaml", ".json", ".log"}
LOG_FILE = "train.log"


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
    # max_epochs, early_stopping, time_budget, paused, interrupted, failed
    stopping_reason: str = ""
    gpu_mem_peak_gb: float = 0.0
    git_commit: str = ""  # code the run started with ("" for runs started before it was kept)
    seconds_per_epoch: float = 0.0  # measured pace (the last 5 epochs, not a session's first)
    eta_hours: float = 0.0  # remaining epochs at that pace (an upper bound: early stopping)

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
    # Total training hours for the experiment over all sessions: when the next epoch would
    # exceed it, training ends for good (fewer epochs) and the model is evaluated.
    max_hours: float | None = None
    restart: bool = False
    # Smaller batch when the GPU runs out of memory. Ultralytics accumulates gradients up
    # to its nominal batch of 64 (`nbs`), so this changes speed far more than results.
    batch: int | None = None
    # Peak GPU memory per epoch (tests inject a fake; default: torch.cuda statistics).
    memory_probe: Callable[[], float | None] | None = None
    # Ultralytics image cache, "disk" only: decoded images saved as .npy beside the JPEGs on
    # the first epoch (deterministic, unlike "ram"). Set at the start of a run; a resumed run
    # keeps the checkpoint's choice, as Ultralytics does not accept `cache` on resume.
    cache: str | None = None

    def machine_args(self) -> dict[str, Any]:
        """Ultralytics arguments that are also accepted when resuming."""
        args: dict[str, Any] = {}
        if self.device is not None:
            args["device"] = self.device
        if self.workers is not None:
            args["workers"] = self.workers
        if self.batch is not None:
            args["batch"] = self.batch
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


def subset_record(subset: TrainSubset | None) -> dict[str, Any] | None:
    if subset is None:
        return None
    summary = subset.summary
    return {
        "name": summary["name"],
        "selection_sha256": summary["selection_sha256"],
        "train_images": summary["selected_images"],
        "fraction": summary["fraction"],
        "seed": summary["seed"],
    }


def prepared_params(prepared: PreparedData) -> dict[str, str]:
    """How the image lists were assembled, as MLflow parameters."""
    record = prepared.record
    params = {"dataset.split_id": prepared.split_id}
    tiles = record.get("tiles")
    params["dataset.tiles"] = tiles["name"] if tiles else "none"
    if tiles:
        for key in ("manifest_md5", "dvc_md5", "tile_size", "overlap", "source_scale"):
            params[f"dataset.tiles_{key}"] = str(tiles[key])
    if record.get("protocol"):
        params["dataset.protocol"] = record["protocol"]["name"]
        params["dataset.protocol_sha256"] = record["protocol"]["assignment_sha256"]
    lists = record.get("lists")
    if lists:
        for split, n in lists["lines"].items():
            params[f"dataset.{split}_list_images"] = str(n)
        for split, n in lists["tiles"].items():
            params[f"dataset.{split}_tiles"] = str(n)
        params["dataset.lists_fingerprint"] = lists["fingerprint"]
    sampling = record.get("sampling")
    if sampling:
        params["sampling.listed_images"] = str(sampling["listed_images"])
        params["sampling.oversampled_images"] = str(sampling["oversampled_images"])
        for name, info in sampling["per_class"].items():
            params[f"sampling.repeat_factor.{name}"] = str(info["repeat_factor"])
    return params


def _log_start(tracker: Tracker, config: TrainConfig, config_path: Path, sha: str, dataset: DatasetInfo, project_root: Path, run_dir: Path, subset: TrainSubset | None = None, prepared: PreparedData | None = None,) -> None:  # fmt: skip
    code = code_version(project_root)
    env = environment_info()
    params = {**config.flat_params(), **dataset.params(), **environment_params(code, env)}
    params["config.file"] = config_path.name
    params["config.sha256"] = sha
    weights = resolve_weights(config.model.weights, project_root)
    if Path(config.model.weights).parent != Path(".") and weights.is_file():
        params["model.weights_sha256"] = file_sha256(weights)  # the model this run starts from
    params["dataset.mode"] = config.data.mode
    params["train.balancing"] = config.balancing
    record = subset_record(subset)
    if record is not None:
        params.update({f"dataset.subset_{k}": str(v) for k, v in record.items()})
    if prepared is not None:
        params.update(prepared_params(prepared))
    tracker.log_params(params)
    described = {
        **dataset.to_dict(),
        "mode": config.data.mode,
        "train_subset": record,
        "split_id": prepared.split_id if prepared else None,
        "balancing": config.balancing,
        **(prepared.record if prepared else {}),
    }
    write_text_lf(run_dir / "dataset.json", json.dumps(described, indent=2) + "\n")
    write_text_lf(run_dir / "environment.json", json.dumps({"code": code, **env}, indent=2) + "\n")
    for path in (config_path, run_dir / "dataset.json", run_dir / "environment.json"):
        tracker.log_artifact(path, "setup")
    if subset is not None:  # the exact list of training images, and its balance report
        for name in (SUMMARY_NAME, SELECTION_NAME):
            tracker.log_artifact(subset.directory / name, "setup/subset")
    sampling = run_dir / "subset" / "sampling.json"
    if sampling.is_file():
        tracker.log_artifact(sampling, "setup")
    tracker.sync()


def _log_results(tracker: Tracker, run_dir: Path, evaluation: EvaluationResult, best: Path) -> None:
    tracker.log_artifact(best, "weights")
    last = run_dir / "weights" / "last.pt"
    if last.is_file() and last != best:
        tracker.log_artifact(last, "weights")
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.suffix in ARTIFACT_SUFFIXES and path.name != STATE_FILE:
            tracker.log_artifact(path, "training")
    if evaluation.save_dir and evaluation.save_dir.is_dir():
        for path in sorted(evaluation.save_dir.iterdir()):
            if path.is_file() and path.suffix in ARTIFACT_SUFFIXES:
                tracker.log_artifact(path, f"evaluation/{evaluation.split}")


@dataclass(frozen=True)
class TrainSubset:
    directory: Path
    stems: frozenset[str]
    summary: dict[str, Any]


def _train_subset(config: TrainConfig, settings: Settings) -> TrainSubset | None:
    name = config.data.train_subset
    if name is None:
        return None
    data_config = load_data_config(settings=settings)
    if name not in data_config.subsets:
        raise TrainingError(
            f"train_subset {name!r} is not defined under `subsets` in the data config "
            f"(defined: {', '.join(data_config.subsets) or 'none'})"
        )
    directory = Path(data_config.subsets_dir) / name
    dataset_root = resolve_path(config.data.dataset, settings.project_root).parent
    try:
        stems, summary = load_subset(directory, dataset_root)
    except SubsetError as exc:
        raise TrainingError(f"subset {name} cannot be used: {exc}") from exc
    return TrainSubset(directory, frozenset(stems), summary)


def _check_dataset(dataset: DatasetInfo, settings: Settings, subset: TrainSubset | None) -> None:
    """Fast integrity check before every session (``roadvision-data verify`` is the full one)."""
    archive = settings.project_root / "data" / "export" / f"{dataset.root.name}.zip"
    subsets = {subset.summary["name"]: subset.directory} if subset else {}
    problems = quick_problems(dataset.root, settings.project_root, archive, subsets)
    if problems:
        raise TrainingError(
            "the dataset is not the approved version: "
            + "; ".join(problems)
            + ". Run `roadvision-data verify` for details."
        )


def _check_same_dataset(run_dir: Path, dataset: DatasetInfo, subset: TrainSubset | None) -> None:
    """A run is never resumed (or evaluated) on another dataset than the one it started on."""
    path = run_dir / "dataset.json"
    if not path.is_file():
        return
    recorded = json.loads(path.read_text(encoding="utf-8"))
    started, now = recorded.get("manifest_md5"), dataset.manifest_md5
    if started and now and started != now:
        raise TrainingError(
            f"{run_dir.name} started on dataset manifest {started}, this dataset is {now}. "
            "Resuming would mix two datasets in one run: restore the original dataset, or use "
            "--restart to train again on this one (the old run folder is kept)."
        )
    started_subset = (recorded.get("train_subset") or {}).get("selection_sha256")
    current_subset = subset.summary["selection_sha256"] if subset else None
    if started_subset != current_subset and (started_subset or "train_subset" in recorded):
        raise TrainingError(
            f"{run_dir.name} started on another training subset ({started_subset}, now "
            f"{current_subset}). Use --restart to train again (the old run folder is kept)."
        )


@dataclass(frozen=True)
class PreparedData:
    """The dataset YAML a run trains on, and how it was assembled (for MLflow)."""

    data_yaml: Path
    split_id: str
    record: dict[str, Any]
    expected_train_images: int | None = None  # list length, checked when resampled


def _lists_fingerprint(entries: dict[str, list[Any]], repeats: list[int] | None) -> str:
    """Machine-independent identity of the image lists (keys and repeats, no paths)."""
    import hashlib

    digest = hashlib.sha256()
    for split in sorted(entries):
        counts = repeats if split == "train" and repeats is not None else [1] * len(entries[split])
        for key, n in sorted((e.key, n) for e, n in zip(entries[split], counts, strict=True)):
            digest.update(f"{split}\t{key}\t{n}\n".encode())
    return digest.hexdigest()


def _prepare_data(config: TrainConfig, settings: Settings, dataset: DatasetInfo, subset: TrainSubset | None, run_dir: Path) -> PreparedData:  # fmt: skip
    spec = config.data
    root = settings.project_root
    data_config = load_data_config(settings=settings)
    split_id = data_config.split_id
    out_dir = run_dir / "subset"
    if spec.subset is not None:  # smoke test: deterministic, so identical when resuming
        data_yaml = make_subset(dataset, spec.subset, config.train.seed, out_dir)
        return PreparedData(data_yaml, split_id, {})
    if not (spec.tiles or spec.split_protocol or spec.sampling.strategy != "none"):
        if subset is None:
            return PreparedData(dataset.yaml_path, split_id, {})
        data_yaml = make_train_subset(dataset, set(subset.stems), out_dir)
        return PreparedData(data_yaml, split_id, {})

    record: dict[str, Any] = {}
    split_of = None
    if spec.split_protocol is not None:
        name = spec.split_protocol
        if name not in data_config.protocols:
            raise TrainingError(f"split_protocol {name!r} is not defined under `protocols`")
        directory = Path(data_config.protocols_dir) / name
        problems = protocol_problems(directory, dataset.root)
        if problems:
            raise TrainingError(f"protocol {name} cannot be used: " + "; ".join(problems))
        split_of = {row["stem"]: row["split"] for row in load_assignment(directory)}
        split_id = data_config.protocol_split_id(name)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        record["protocol"] = {"name": name, "assignment_sha256": summary["assignment_sha256"]}

    tiles_root = None
    if spec.tiles is not None:
        tiles_root = resolve_path(spec.tiles, root)
        if tiles_root.suffix in (".yaml", ".yml"):
            tiles_root = tiles_root.parent
        problems = tiles_problems(tiles_root, dataset.root)
        problems += [f"{c.name}: {c.detail}" for c in manifest_checks(tiles_root, {}) if c.status == "fail"]  # fmt: skip
        if problems:
            raise TrainingError("the tiled dataset cannot be used: " + "; ".join(problems))
        tiles_info = describe_dataset(tiles_root / "dataset.yaml", root)
        summary = json.loads((tiles_root / "summary.json").read_text(encoding="utf-8"))
        record["tiles"] = {
            "name": tiles_root.name,
            "manifest_md5": tiles_info.manifest_md5,
            "dvc_md5": tiles_info.dvc_md5,
            "tile_size": summary["settings"]["tile_size"],
            "overlap": summary["settings"]["overlap"],
            "source_scale": summary["settings"]["source_scale"],
        }

    try:
        entries, whole, tiles = collect_entries(
            dataset,
            train_stems=set(subset.stems) if subset else None,
            tiles_root=tiles_root,
            split_of=split_of,
        )
    except DatasetError as exc:
        raise TrainingError(str(exc)) from exc
    repeats = None
    if spec.sampling.strategy == "repeat_factor":
        train = entries["train"]
        plan = repeat_factor_plan(
            [classes_in_label(e.label) for e in train],
            [e.key for e in train],
            num_classes=len(dataset.names),
            threshold=spec.sampling.threshold,
            max_repeat=spec.sampling.max_repeat,
            seed=config.train.seed,
            class_names=dataset.names,
        )
        repeats = plan.repeats
        record["sampling"] = plan.summary
        out_dir.mkdir(parents=True, exist_ok=True)
        write_text_lf(out_dir / "sampling.json", json.dumps(plan.summary, indent=2) + "\n")
    data_yaml = make_listed_dataset(dataset, entries, out_dir, repeats=repeats)
    lines = {s: count_lines(out_dir / f"{s}.txt") for s in entries if (out_dir / f"{s}.txt").is_file()}  # fmt: skip
    record["lists"] = {
        "lines": lines,
        "whole_images": whole,
        "tiles": tiles,
        "fingerprint": _lists_fingerprint(entries, repeats),
    }
    expected = lines["train"] if repeats is not None else None
    return PreparedData(data_yaml, split_id, record, expected)


def _check_same_lists(run_dir: Path, prepared: PreparedData) -> None:
    """Resuming must rebuild exactly the image lists the run started with."""
    path = run_dir / "dataset.json"
    if not path.is_file():
        return
    recorded = (json.loads(path.read_text(encoding="utf-8")).get("lists") or {}).get("fingerprint")
    current = (prepared.record.get("lists") or {}).get("fingerprint")
    if recorded != current and (recorded or current):
        raise TrainingError(
            f"{run_dir.name} started on other image lists (tiles, protocol or sampling "
            "changed). Use --restart to train again (the old run folder is kept)."
        )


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
    subset = _train_subset(config, settings)
    _check_dataset(dataset, settings, subset)
    run_dir = settings.runs_path / config.experiment.name

    mode, state = _plan(run_dir, RunState.load(run_dir), sha, options, resumable)
    if state is not None:
        _check_same_dataset(run_dir, dataset, subset)
    if mode == "fresh" and Path(config.model.weights).parent != Path("."):
        weights = resolve_weights(config.model.weights, root)
        if not weights.is_file():
            raise TrainingError(
                f"{weights} not found: this experiment starts from another run's model. Create "
                "it with `roadvision-train checkpoint --config <that run's config>` or get it "
                f"with `dvc pull {Path(config.model.weights).parent}.dvc`."
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    with log_to_file(run_dir / LOG_FILE):
        logger.info(f"{config.experiment.name}: {mode} ({run_dir}), dataset {config.data.mode}")
        return _execute(config, config_path, sha, settings, options, dataset, subset, run_dir, mode, state, model_factory, tracker_factory)  # fmt: skip


def _execute(config: TrainConfig, config_path: Path, sha: str, settings: Settings, options: TrainOptions, dataset: DatasetInfo, subset: TrainSubset | None, run_dir: Path, mode: str, state: RunState | None, model_factory: ModelFactory, tracker_factory: TrackerFactory,) -> TrainingResult:  # fmt: skip
    root = settings.project_root
    prepared = _prepare_data(config, settings, dataset, subset, run_dir)
    if state is not None:
        _check_same_lists(run_dir, prepared)
    data_yaml = prepared.data_yaml
    if subset is not None:
        logger.info(
            f"training subset {subset.summary['name']}: {len(subset.stems)} of "
            f"{subset.summary['train_images']} training images; val/test complete"
        )
    lists = prepared.record.get("lists")
    if lists:
        logger.info(
            f"image lists: {lists['lines']} (whole images {lists['whole_images']}, tiles "
            f"{lists['tiles']}); balancing {config.balancing}; split {prepared.split_id}"
        )

    tags = {
        "experiment_id": config.experiment.id,
        "description": config.experiment.description,
        "phase": "4",
        "dataset_mode": config.data.mode,
        "split_id": prepared.split_id,
        "balancing": config.balancing,
    }
    tracker = tracker_factory(
        settings=settings,
        run_name=config.experiment.name,
        tags=tags,
        run_id=state.mlflow_run_id if state else None,
    )
    new_mlflow_run = state is None or tracker.run_id != state.mlflow_run_id
    commit = code_version(root)["git_commit"]
    if state is None:
        state = RunState(config.experiment.name, sha, tracker.run_id, "running", git_commit=commit)
    else:
        if state.git_commit and commit != state.git_commit:
            logger.warning(
                f"{config.experiment.name} started on commit {state.git_commit[:12]}, this "
                f"session runs {commit[:12]}: check out the original commit to resume with "
                "the same code (the Colab notebook does this itself)"
            )
            tracker.set_tags({f"code.git_commit_session{state.sessions + 1}": commit})
        if new_mlflow_run:  # the store was lost (e.g. not mirrored): record the link
            tracker.set_tags({"continues_lost_run": state.mlflow_run_id})
            state.mlflow_run_id = tracker.run_id
        state.sessions += 1
    state.save(run_dir)
    if new_mlflow_run:
        _log_start(tracker, config, config_path, sha, dataset, root, run_dir, subset, prepared)
    tracker.set_tags({"status": "running", "sessions": str(state.sessions)})

    if mode in ("fresh", "resume"):
        _train(mode, config, settings, options, run_dir, data_yaml, state, tracker, model_factory, prepared, dataset)  # fmt: skip

    try:
        evaluation, metrics_file = _evaluate(config, options, run_dir, data_yaml, dataset, state, tracker, model_factory, prepared)  # fmt: skip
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


def _evaluate(config: TrainConfig, options: TrainOptions, run_dir: Path, data_yaml: Path, dataset: DatasetInfo, state: RunState, tracker: Tracker, model_factory: ModelFactory, prepared: PreparedData | None = None,) -> tuple[EvaluationResult, Path]:  # fmt: skip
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
        batch=options.batch or config.train.batch,
        device=options.device,
        output_dir=run_dir / "eval_val",
        model_factory=model_factory,
    )
    evaluation.extra["training_duration_s"] = state.train_seconds
    evaluation.extra["epochs_trained"] = float(state.epochs_done)
    if state.best_epoch:
        evaluation.extra["best_epoch"] = float(state.best_epoch)
    if state.gpu_mem_peak_gb:
        evaluation.extra["gpu_mem_peak_gb"] = state.gpu_mem_peak_gb
    if state.epochs_done:
        evaluation.extra["seconds_per_epoch"] = state.train_seconds / state.epochs_done
    tracker.log_metrics(evaluation.tracking_metrics())
    tracker.set_tags({"train.stopping_reason": state.stopping_reason or "unknown"})

    metrics_file = run_dir / "metrics.json"
    record = prepared.record if prepared else {}
    summary = {
        "experiment": config.experiment.model_dump(),
        "mlflow_run_id": tracker.run_id,
        "weights": best.name,
        "model": config.model.weights,
        "imgsz": config.train.imgsz,
        "dataset": {
            "manifest_md5": dataset.manifest_md5,
            "dvc_md5": dataset.dvc_md5,
            "mode": config.data.mode,
            "split_id": prepared.split_id if prepared else None,
            "tiles": (record.get("tiles") or {}).get("name"),
            "balancing": config.balancing,
            "train_list_images": (record.get("lists") or {}).get("lines", {}).get("train"),
        },
        "training": {
            "epochs_trained": state.epochs_done,
            "epochs_max": config.train.epochs,
            "best_epoch": state.best_epoch or None,
            "stopping_reason": state.stopping_reason or "unknown",
            "train_seconds": state.train_seconds,
            "sessions": state.sessions,
            "gpu_mem_peak_gb": state.gpu_mem_peak_gb or None,
        },
        **evaluation.to_dict(),
    }
    write_text_lf(metrics_file, json.dumps(summary, indent=2) + "\n")
    _log_results(tracker, run_dir, evaluation, best)
    return evaluation, metrics_file


def _train(mode: str, config: TrainConfig, settings: Settings, options: TrainOptions, run_dir: Path, data_yaml: Path, state: RunState, tracker: Tracker, model_factory: ModelFactory, prepared: PreparedData | None = None, dataset: DatasetInfo | None = None,) -> None:  # fmt: skip

    def on_epoch(report: EpochReport) -> None:
        state.epochs_done = report.epoch
        state.train_seconds += report.seconds
        state.seconds_per_epoch = round(epoch_logger.seconds_per_epoch or 0.0, 1)
        state.eta_hours = round(epoch_logger.eta_hours or 0.0, 3)
        if report.is_best:
            state.best_epoch = report.epoch
        if report.gpu_mem_gb is not None:
            state.gpu_mem_peak_gb = max(state.gpu_mem_peak_gb, report.gpu_mem_gb)
        if report.stopping_reason:
            state.stopping_reason = report.stopping_reason
        state.save(run_dir)

    def on_train_end() -> None:
        state.status = "trained"
        state.save(run_dir)

    expected = prepared.expected_train_images if prepared else None
    if expected is None and prepared is not None:  # not resampled: check, but only warn
        lines = (prepared.record.get("lists") or {}).get("lines", {})
        expected = lines.get("train")
    epoch_logger = EpochLogger(
        tracker,
        on_epoch=on_epoch,
        on_train_end=on_train_end,
        session_hours=options.session_hours,
        expected_train_images=expected,
        strict_train_images=bool(prepared and prepared.expected_train_images is not None),
        class_names=dataset.names if dataset else None,
        memory_probe=options.memory_probe or cuda_memory_gb,
        budget_hours=options.max_hours,
        spent_seconds=state.train_seconds,
    )
    args = config.ultralytics_args()
    if mode == "fresh":
        weights = resolve_weights(config.model.weights, settings.project_root)
        weights.parent.mkdir(parents=True, exist_ok=True)
        model = model_factory(str(weights))
        call = {"data": str(data_yaml), "save_dir": str(run_dir), **args}
        if options.cache:
            call["cache"] = options.cache
            tracker.set_tags({"train.cache": options.cache})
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
        state.stopping_reason = "paused"
        state.save(run_dir)
        tracker.set_tags({"status": "paused"})
        tracker.finish("KILLED")  # resumable: run the same command again
        raise
    except KeyboardInterrupt:
        state.stopping_reason = "interrupted"
        state.save(run_dir)
        tracker.set_tags({"status": "interrupted"})
        tracker.finish("KILLED")  # still resumable: run the same command again
        raise
    except Exception:
        state.stopping_reason = "failed"
        state.save(run_dir)
        tracker.set_tags({"status": "failed"})
        tracker.finish("FAILED")
        raise
    state.status = "trained"
    state.save(run_dir)
    tracker.set_tags({"ultralytics_mlflow_callbacks_removed": str(epoch_logger.removed_callbacks)})
