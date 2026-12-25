"""RoadVision training: train experiments and browse their MLflow runs.

    roadvision-train run --config configs/train/yolo11n_baseline.yaml [--device 0]
                         [--workers N] [--batch N] [--session-hours H] [--max-hours H]
                         [--cache disk] [--restart] [--allow-cpu]
    roadvision-train compare   --config FILE [FILE ...] [--metric mAP50-95]
    roadvision-train evaluate  --config FILE [--split val|test] [--device 0] [--batch N]
                               [--onnx FILE] [--save-predictions] [--label NAME]
                               [--no-tracking] [--overwrite]
    roadvision-train accept    --candidate FILE --baseline FILE [--reference FILE]
                               [--label NAME] [--benchmarks DIR] [--resamples N] [--out DIR]
    roadvision-train report    [--split val|test] [--out DIR]
    roadvision-train show      --config FILE   # what `run` would do next (no torch needed)
    roadvision-train checkpoint --config FILE   # best.pt + model.json for `dvc add`
    roadvision-train export    [--experiments NAME ...] [--out FILE]
    roadvision-train ui        [--store DIR] [--port 5000]
    roadvision-train localize  [--store DIR]

`run` is safe to repeat: it resumes an interrupted training, evaluates a trained one, and
refuses to overwrite a finished one (unless --restart). It refuses to train on the CPU
unless the experiment is a smoke test or --allow-cpu is given.

Exit codes: 0 finished, 2 error, 3 paused by --session-hours (run it again to continue),
4 CUDA out of memory (run it again with a smaller --batch: it resumes). `accept`: 0 every
promotion condition holds, 5 at least one fails, 6 none fails but some are still pending.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from roadvision.training.acceptance import AcceptanceError
from roadvision.training.callbacks import TrainingPaused
from roadvision.training.checkpoint import CheckpointError, publish_checkpoint
from roadvision.training.config import TrainConfig, load_train_config
from roadvision.training.dataset import DatasetError
from roadvision.training.environment import environment_info
from roadvision.training.final_eval import (
    LABEL_PATTERN,
    EvaluationError,
    default_predictor_factory,
    evaluate_experiment,
)
from roadvision.training.report import ReportError, write_report
from roadvision.training.tracking import (
    ARTIFACTS_NAME,
    DB_NAME,
    LocalStore,
    MirrorBusyError,
    copy_sqlite,
    localize_store,
)
from roadvision.training.train import STATE_FILE, TrainingError, TrainOptions, run_training
from roadvision.utils.config import ConfigError
from roadvision.utils.log import get_logger, setup_logging
from roadvision.utils.paths import ProjectRootNotFoundError, resolve_path
from roadvision.utils.settings import Settings, get_settings

logger = get_logger("roadvision.training")
EXIT_PAUSED = 3
EXIT_OUT_OF_MEMORY = 4  # CUDA out of memory: run again with a smaller --batch (it resumes)


def is_cuda_out_of_memory(exc: BaseException) -> bool:
    """torch.OutOfMemoryError (a RuntimeError), recognised without importing torch."""
    return type(exc).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc)


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def check_device(device: str | None, config: TrainConfig, allow_cpu: bool) -> None:
    """Never start a full training on the CPU by accident (it would take days).

    The CPU is accepted for smoke tests (experiments with `data.subset`) and with
    --allow-cpu. Without a CUDA GPU, Ultralytics would silently fall back to the CPU.
    """
    choice = (device or "").strip().lower()
    if choice == "mps" or config.data.subset is not None or allow_cpu:
        return
    if choice == "cpu":
        raise TrainingError(
            f"refusing to train {config.experiment.name} on the CPU: a full experiment would "
            "take days. Use a GPU (--device 0), the smoke test "
            "(configs/train/smoke.yaml), or --allow-cpu if you really mean it."
        )
    if not cuda_available():
        raise TrainingError(
            "PyTorch sees no CUDA GPU, so training would silently run on the CPU. Install the "
            "CUDA build of PyTorch (docs/CLASSMATE_GPU_TRAINING_GUIDE.md) and check with "
            "`roadvision-env --train`; for a CPU smoke test use configs/train/smoke.yaml."
        )


def run_command(settings: Settings, args: argparse.Namespace) -> int:
    config = load_train_config(Path(args.config), settings.project_root)
    check_device(args.device, config, args.allow_cpu)
    options = TrainOptions(
        device=args.device,
        workers=args.workers,
        session_hours=args.session_hours,
        max_hours=args.max_hours,
        restart=args.restart,
        batch=args.batch,
        cache=args.cache,
    )
    try:
        result = run_training(Path(args.config), settings, options)
    except RuntimeError as exc:
        if not is_cuda_out_of_memory(exc):
            raise
        logger.error(
            f"CUDA out of memory at batch {args.batch or config.train.batch}: run the same "
            "command with a smaller --batch (e.g. half); training resumes from the last epoch"
        )
        return EXIT_OUT_OF_MEMORY
    except TrainingPaused as exc:
        logger.warning(str(exc))
        return EXIT_PAUSED
    logger.info(f"metrics: {result.metrics_file}")
    return 0


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def compare_command(settings: Settings, args: argparse.Namespace) -> int:
    """Validation results of finished experiments, best first (the test split stays unused)."""
    rows, identities = [], set()
    for config_file in args.config:
        config = load_train_config(Path(config_file), settings.project_root)
        run_dir = settings.runs_path / config.experiment.name
        metrics = _read_json(run_dir / "metrics.json")
        if not metrics:
            logger.error(f"{config.experiment.name} has no metrics.json yet (not finished)")
            return 2
        dataset = _read_json(run_dir / "dataset.json")
        subset = (dataset.get("train_subset") or {}).get("selection_sha256")
        identities.add((dataset.get("manifest_md5"), subset))
        rows.append((metrics["overall"][args.metric], config, metrics))
    rows.sort(key=lambda row: row[0], reverse=True)

    header = ("experiment", "weights", "imgsz", "mAP50", "mAP50-95", "P", "R", "MLflow run")
    print("{:<28} {:<12} {:>5} {:>7} {:>8} {:>6} {:>6}  {}".format(*header))
    for _, config, metrics in rows:
        o = metrics["overall"]
        print(
            f"{config.experiment.name:<28} {config.model.weights:<12} {config.train.imgsz:>5} "
            f"{o['mAP50']:>7.4f} {o['mAP50-95']:>8.4f} {o['precision']:>6.3f} "
            f"{o['recall']:>6.3f}  {metrics['mlflow_run_id']}"
        )
    if len(identities) > 1:
        logger.warning("these runs used different datasets or subsets: not directly comparable")
    best = rows[0][1]
    print(f"\nbest on validation {args.metric}: {best.experiment.name} ({best.model.weights})")
    return 0


def onnx_predictor_factory(path: Path) -> Callable[[Path, TrainConfig], Any]:
    """Score the experiment's ONNX export instead of best.pt (same images, same scorer)."""
    from roadvision.models.onnx_detector import OnnxDetector, onnx_predictor

    def factory(weights: Path, config: TrainConfig) -> Any:
        detector = OnnxDetector.load(path)
        if detector.imgsz != config.train.imgsz:
            raise EvaluationError(f"{path} takes {detector.imgsz} px, {config.experiment.name} was trained at {config.train.imgsz}")  # fmt: skip
        return onnx_predictor(detector)

    return factory


def evaluate_command(settings: Settings, args: argparse.Namespace) -> int:
    """Whole-image COCO-style metrics of a trained experiment (sliced inference if tiled)."""
    factory, variant = default_predictor_factory(args.device, args.batch), None
    if args.onnx:
        factory, variant = onnx_predictor_factory(Path(args.onnx)), "onnx"
    try:
        outcome = evaluate_experiment(
            Path(args.config),
            settings,
            split=args.split,
            predictor_factory=factory,
            save_predictions=args.save_predictions,
            variant=variant,
            label=args.label,
            track=not args.no_tracking,
            overwrite=args.overwrite,
        )
    except RuntimeError as exc:
        if not is_cuda_out_of_memory(exc):
            raise
        logger.error("CUDA out of memory: run the same command with a smaller --batch")
        return EXIT_OUT_OF_MEMORY
    print(f"{outcome.metrics_file}")
    return 0


def report_command(settings: Settings, args: argparse.Namespace) -> int:
    out = resolve_path(Path(args.out), settings.project_root) if args.out else None
    text, _ = write_report(settings, args.split, out, args.tolerance)
    print(text)
    if out is not None:
        logger.info(f"report written to {out / 'README.md'}")
    return 0


STATE_KEYS = (
    "status",
    "epochs_done",
    "best_epoch",
    "sessions",
    "stopping_reason",
    "seconds_per_epoch",
    "eta_hours",
    "train_seconds",
    "mlflow_run_id",
)


EXIT_REJECTED = 5  # accept: at least one promotion condition fails
EXIT_INCOMPLETE = 6  # accept: none fails, some are still pending


def accept_command(settings: Settings, args: argparse.Namespace) -> int:
    """Promotion conditions for a candidate against the champion; changes nothing else."""
    from roadvision.training.acceptance import run_acceptance

    outcome = run_acceptance(
        Path(args.candidate),
        Path(args.baseline),
        settings,
        reference=Path(args.reference) if args.reference else None,
        label=args.label,
        benchmarks=Path(args.benchmarks) if args.benchmarks else None,
        resamples=args.resamples,
        seed=args.seed,
        recipe_changes=args.recipe_change or ["data.train_subset"],
        out=Path(args.out) if args.out else None,
        overwrite=args.overwrite,
    )
    width = max(len(c.name) for c in outcome.checks)
    for check in outcome.checks:
        kind = "" if check.gate else " (not a condition)"
        print(f"{check.status.upper():8} {check.name:{width}}  {check.detail}{kind}")
    print(f"\nverdict: {outcome.verdict.upper()}  ({outcome.files[1]})")
    if outcome.verdict == "accepted":
        print(
            "Every promotion condition holds. Nothing was registered: promote only with explicit "
            "approval, through roadvision-model register."
        )
        return 0
    return EXIT_REJECTED if outcome.verdict == "rejected" else EXIT_INCOMPLETE


def show_command(settings: Settings, args: argparse.Namespace) -> int:
    """What `run` would train, and where that run stands, without importing torch."""
    config = load_train_config(Path(args.config), settings.project_root)
    run_dir = settings.runs_path / config.experiment.name
    state = _read_json(run_dir / STATE_FILE)
    last = run_dir / "weights" / "last.pt"
    if not state:
        next_step = "start a new training"
    elif state.get("status") == "finished":
        next_step = "nothing: finished (--restart trains again, keeping the old folder)"
    elif state.get("status") == "trained":
        next_step = "evaluate the trained model"
    else:
        next_step = "resume from last.pt" if last.is_file() else "start over (no last.pt)"
    info = {
        "experiment": config.experiment.name,
        "model": config.model.weights,
        "mode": config.data.mode,
        "tiles": str(config.data.tiles) if config.data.tiles else None,
        "balancing": config.balancing,
        "ultralytics_args": config.ultralytics_args(),
        "run_dir": str(run_dir),
        "state": {k: state.get(k) for k in STATE_KEYS} if state else None,
        "next_run_will": next_step,
    }
    print(json.dumps(info, indent=2, default=str))
    return 0


def checkpoint_command(settings: Settings, args: argparse.Namespace) -> int:
    """Put a finished run's best.pt and its records where DVC tracks models."""
    out = publish_checkpoint(Path(args.config), settings)
    folder = out.relative_to(settings.project_root).as_posix()
    print(f"{folder}/ is ready. Version it with DVC and commit the pointer:")
    print(f"  dvc add {folder}")
    print(f"  dvc push {folder}.dvc")
    print(f"  git add {folder}.dvc")
    return 0


MACHINE_KEYS = ("device", "cuda", "gpu_memory_gb", "cpu", "ram_gb", "platform")


def export_runs(settings: Settings, out: Path, experiments: Sequence[str] | None) -> Path:
    """One zip with run folders and a consistent copy of the MLflow store, to hand back.

    The database is copied with SQLite's backup API, so the export is consistent even if
    the UI is open. Run IDs are kept; on the receiving machine,
    ``roadvision-train ui --store <unzipped>/roadvision-export/mlflow`` rewrites the
    artifact paths.
    """
    runs = settings.runs_path
    if experiments:
        names = list(experiments)
    else:
        names = sorted(
            p.name for p in runs.glob("*") if (p / STATE_FILE).is_file() and ".old-" not in p.name
        )
    missing = [n for n in names if not (runs / n / STATE_FILE).is_file()]
    if missing or not names:
        raise TrainingError(f"no run folder for {missing or 'any experiment'} in {runs}")
    store = LocalStore(settings.mlflow_path)
    if not store.db_path.is_file():
        raise TrainingError(f"no MLflow store at {store.path}")

    env = environment_info()
    summary: dict = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {key: env.get(key) for key in MACHINE_KEYS},
        "experiments": {},
    }
    prefix = "roadvision-export"
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory() as tmp,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf,
    ):
        snapshot = Path(tmp) / DB_NAME
        copy_sqlite(store.db_path, snapshot)
        zf.write(snapshot, f"{prefix}/mlflow/{DB_NAME}")
        marker = store.path / "store.json"
        if marker.is_file():
            zf.write(marker, f"{prefix}/mlflow/store.json")
        for path in sorted((store.path / ARTIFACTS_NAME).rglob("*")):
            if path.is_file():
                zf.write(path, f"{prefix}/mlflow/{path.relative_to(store.path).as_posix()}")
        for name in names:
            run_dir = runs / name
            for path in sorted(run_dir.rglob("*")):
                if path.is_file():
                    zf.write(path, f"{prefix}/runs/{name}/{path.relative_to(run_dir).as_posix()}")
            state = _read_json(run_dir / STATE_FILE)
            summary["experiments"][name] = {
                "mlflow_run_id": state.get("mlflow_run_id"),
                "status": state.get("status"),
                "epochs_done": state.get("epochs_done"),
                "val_overall": _read_json(run_dir / "metrics.json").get("overall"),
            }
        zf.writestr(f"{prefix}/export_manifest.json", json.dumps(summary, indent=2) + "\n")
    return out


def export_command(settings: Settings, args: argparse.Namespace) -> int:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    default = settings.project_root / "exports" / f"roadvision-export-{stamp}.zip"
    out = resolve_path(Path(args.out), settings.project_root) if args.out else default
    out = export_runs(settings, out, args.experiments)
    size_mb = out.stat().st_size / 1e6
    logger.info(f"export ready: {out} ({size_mb:.1f} MB). Send it to the project owner.")
    return 0


def _store(settings: Settings, args: argparse.Namespace) -> Path:
    return Path(args.store).resolve() if args.store else settings.mlflow_path


def localize_command(settings: Settings, args: argparse.Namespace) -> int:
    changed = localize_store(_store(settings, args))
    logger.info(f"store ready ({changed} artifact locations updated)")
    return 0


def ui_command(settings: Settings, args: argparse.Namespace) -> int:
    store_path = _store(settings, args)
    localize_store(store_path)
    store = LocalStore(store_path)
    command = [
        sys.executable, "-m", "mlflow", "ui",
        "--backend-store-uri", store.tracking_uri,
        "--port", str(args.port),
    ]  # fmt: skip
    logger.info(f"MLflow UI at http://127.0.0.1:{args.port} (Ctrl+C to stop)")
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 0


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def _label(value: str) -> str:
    if not LABEL_PATTERN.match(value):
        raise argparse.ArgumentTypeError(f"use letters, digits and underscores only, got {value!r}")
    return value


def _positive_hours(value: str) -> float:
    hours = float(value)
    if not hours > 0:
        raise argparse.ArgumentTypeError(f"must be a positive number of hours, got {value}")
    return hours


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roadvision-train", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="train one experiment (resumes automatically)")
    run.add_argument("--config", required=True, help="experiment YAML, e.g. configs/train/...")
    run.add_argument("--device", help="'cpu', '0' (first GPU), ... (default: automatic)")
    run.add_argument("--workers", type=int, help="dataloader workers (default: Ultralytics)")
    run.add_argument(
        "--batch", type=_positive_int, help="override the batch (e.g. after CUDA out of memory)"
    )
    run.add_argument(
        "--session-hours",
        type=_positive_hours,
        help="pause before this session has trained H hours (resume by running again)",
    )
    run.add_argument(
        "--max-hours",
        type=_positive_hours,
        help="total training hours over all sessions: end early (evaluated) rather than exceed",
    )
    run.add_argument(
        "--cache",
        choices=["disk"],
        help="Ultralytics image cache (.npy beside the images), chosen when a run starts",
    )
    run.add_argument(
        "--restart", action="store_true", help="start over (the old run folder is kept)"
    )
    run.add_argument(
        "--allow-cpu", action="store_true", help="accept training a full experiment on the CPU"
    )
    run.set_defaults(handler=run_command)

    compare = sub.add_parser("compare", help="rank finished experiments by a validation metric")
    compare.add_argument("--config", nargs="+", required=True, help="experiment YAML files")
    compare.add_argument(
        "--metric", default="mAP50-95", choices=["mAP50", "mAP50-95", "precision", "recall", "f1"]
    )
    compare.set_defaults(handler=compare_command)

    evaluate = sub.add_parser(
        "evaluate", help="whole-image metrics per class, size and country (sliced if tiled)"
    )
    evaluate.add_argument("--config", required=True, help="experiment YAML of a trained run")
    evaluate.add_argument("--split", default="val", choices=["val", "test"],
                          help="val (default) to compare; test only for the final model")  # fmt: skip
    evaluate.add_argument("--device", help="'0' (first GPU), 'cpu', ...")
    evaluate.add_argument("--batch", type=_positive_int, help="inference batch")
    evaluate.add_argument(
        "--onnx", help="score this ONNX export instead of best.pt (to coco_<split>_onnx)"
    )
    evaluate.add_argument("--save-predictions", action="store_true",
                          help="also write coco_<split>/predictions.csv.gz")  # fmt: skip
    evaluate.add_argument(
        "--label", type=_label,
        help="score beside the recorded results: coco_<split>[_onnx]_<label>, nothing replaced",
    )  # fmt: skip
    evaluate.add_argument("--no-tracking", action="store_true",
                          help="write the files only; leave the run's MLflow record as it is")  # fmt: skip
    evaluate.add_argument("--overwrite", action="store_true",
                          help="replace an existing metrics.json (refused by default)")  # fmt: skip
    evaluate.set_defaults(handler=evaluate_command)

    accept = sub.add_parser(
        "accept", help="may a candidate replace the champion? (reads results, changes nothing)"
    )
    accept.add_argument("--candidate", required=True, help="experiment YAML of the candidate")
    accept.add_argument("--baseline", required=True,
                        help="experiment YAML of the champion it must beat")  # fmt: skip
    accept.add_argument("--reference", help="experiment YAML of the single-factor reference")
    accept.add_argument("--label", type=_label,
                        help="compare coco_val_<label> results (evaluate --label), not coco_val")  # fmt: skip
    accept.add_argument("--benchmarks", help="folder with <experiment>.json of both models")
    accept.add_argument("--resamples", type=int, default=1000,
                        help="paired-bootstrap resamples (0: none; default 1000)")  # fmt: skip
    accept.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    accept.add_argument("--recipe-change", action="append", metavar="FIELD",
                        help="config field the candidate may change against the reference "
                             "(repeatable; default data.train_subset)")  # fmt: skip
    accept.add_argument("--out", help="report folder (default reports/acceptance/<candidate>[_<label>])")  # fmt: skip
    accept.add_argument("--overwrite", action="store_true", help="replace an earlier report")
    accept.set_defaults(handler=accept_command)

    report = sub.add_parser("report", help="E0-E5 comparison table from the run folders")
    report.add_argument("--split", default="val", choices=["val", "test"])
    report.add_argument("--out", help="write README.md and summary.json there")
    report.add_argument("--tolerance", type=float, default=0.01,
                        help="mAP50-95 margin for the cheapest-model choice")  # fmt: skip
    report.set_defaults(handler=report_command)

    show = sub.add_parser("show", help="the validated experiment and where its run stands")
    show.add_argument("--config", required=True, help="experiment YAML")
    show.set_defaults(handler=show_command)

    checkpoint = sub.add_parser(
        "checkpoint", help="copy a finished run's best.pt + model.json to models/checkpoints/"
    )
    checkpoint.add_argument("--config", required=True, help="experiment YAML of a finished run")
    checkpoint.set_defaults(handler=checkpoint_command)

    export = sub.add_parser("export", help="zip run folders + the MLflow store to hand back")
    export.add_argument(
        "--experiments", nargs="+", metavar="NAME", help="default: every run folder"
    )
    export.add_argument("--out", help="zip file (default: exports/roadvision-export-<time>.zip)")
    export.set_defaults(handler=export_command)

    for name, handler, text in (
        ("ui", ui_command, "open the MLflow UI on a store"),
        ("localize", localize_command, "fix artifact paths of a store copied from Colab"),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("--store", help="MLflow store folder (default: ROADVISION_MLFLOW_DIR)")
        if name == "ui":
            command.add_argument("--port", type=int, default=5000)
        command.set_defaults(handler=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = get_settings()
    except (ValidationError, ProjectRootNotFoundError) as exc:
        setup_logging()
        logger.error(f"invalid settings: {exc}")
        return 2
    setup_logging(settings.log_level, settings.log_format)
    try:
        return args.handler(settings, args)
    except (AcceptanceError, CheckpointError, ConfigError, DatasetError, EvaluationError, MirrorBusyError, ReportError, TrainingError, FileNotFoundError) as exc:  # fmt: skip
        logger.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
