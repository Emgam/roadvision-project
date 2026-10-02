"""RoadVision training: train experiments and browse their MLflow runs.

    roadvision-train run --config configs/train/yolo11n_baseline.yaml [--device 0]
                         [--workers N] [--session-hours H] [--restart]
    roadvision-train ui        [--store DIR] [--port 5000]
    roadvision-train localize  [--store DIR]

`run` is safe to repeat: it resumes an interrupted training, evaluates a trained one, and
refuses to overwrite a finished one (unless --restart).

Exit codes: 0 finished, 2 error, 3 paused by --session-hours (run it again to continue).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from roadvision.training.callbacks import TrainingPaused
from roadvision.training.dataset import DatasetError
from roadvision.training.tracking import LocalStore, localize_store
from roadvision.training.train import TrainingError, TrainOptions, run_training
from roadvision.utils.config import ConfigError
from roadvision.utils.log import get_logger, setup_logging
from roadvision.utils.paths import ProjectRootNotFoundError
from roadvision.utils.settings import Settings, get_settings

logger = get_logger("roadvision.training")
EXIT_PAUSED = 3


def run_command(settings: Settings, args: argparse.Namespace) -> int:
    options = TrainOptions(
        device=args.device,
        workers=args.workers,
        session_hours=args.session_hours,
        restart=args.restart,
    )
    try:
        result = run_training(Path(args.config), settings, options)
    except TrainingPaused as exc:
        logger.warning(str(exc))
        return EXIT_PAUSED
    logger.info(f"metrics: {result.metrics_file}")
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
        "--session-hours",
        type=_positive_hours,
        help="pause before this session has trained H hours (resume by running again)",
    )
    run.add_argument(
        "--restart", action="store_true", help="start over (the old run folder is kept)"
    )
    run.set_defaults(handler=run_command)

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
    except (ConfigError, DatasetError, TrainingError, FileNotFoundError) as exc:
        logger.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
