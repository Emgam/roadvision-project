"""``roadvision-gpu``: the one command a training machine needs (Windows and Linux alike).

    roadvision-gpu check                       # Python, CUDA PyTorch, GPU, DVC remote, data
    roadvision-gpu pull   [--tiles] [--if-needed]  # dvc pull + unpack + verify the dataset(s)
    roadvision-gpu verify [--tiles]            # prove the data is the approved version
    roadvision-gpu list                        # experiments, their configs and status
    roadvision-gpu train  E1 [--model n|s] [--device 0] [--batch N] [--workers N]
                          [--session-hours H] [--restart] [--dry-run]
    roadvision-gpu evaluate E1 [--split val]   # whole-image metrics (sliced for E4)
    roadvision-gpu report                      # E0-E5 table -> reports/experiments
    roadvision-gpu export [E1 ...]             # zip runs + MLflow store to send back

It only chains the project's own commands (``roadvision-env``, ``roadvision-data``,
``roadvision-train``, ``dvc``), so every step can also be run by hand. Experiments are
named by code: ``E3``, ``E4`` and ``E5a``/``E5b`` resolve to the YOLO11n or YOLO11s
variant from the finished E1/E2 results (or ``--model``), see ``docs/EXPERIMENTS.md``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import ValidationError

from roadvision.data import cli as data_cli
from roadvision.training import cli as train_cli
from roadvision.training.report import REGISTRY, ReportError, load_row, resolve
from roadvision.utils import env_check
from roadvision.utils.config import load_data_config
from roadvision.utils.log import get_logger, setup_logging
from roadvision.utils.paths import ProjectRootNotFoundError
from roadvision.utils.settings import Settings, get_settings

logger = get_logger("roadvision.gpu")
Runner = Callable[[Sequence[str]], int]


def run_external(command: Sequence[str]) -> int:  # pragma: no cover - runs dvc
    logger.info("$ " + " ".join(command))
    return subprocess.call(list(command))


def _archives(settings: Settings, tiles: bool) -> list[tuple[str, Path]]:
    config = load_data_config(settings=settings)
    export = settings.project_root / "data" / "export"
    stages = [("package", export / f"{Path(config.processed_dir).name}.zip")]
    if tiles and config.tiling is not None:
        stages.append(("package_tiles", export / f"{Path(config.tiling.output_dir).name}.zip"))
    return stages


def pull(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    if shutil.which("dvc") is None and external is run_external:
        logger.error('dvc is not installed: pip install -e ".[train]" (see the guide)')
        return 2
    stages = _archives(settings, args.tiles)
    if args.if_needed:
        present = _present(args.tiles)
        stages = [stage for stage, ok in zip(stages, present, strict=False) if not ok]
        if not stages:
            logger.info("the dataset(s) are already here and match dvc.lock: nothing to pull")
            return 0
        logger.info("to pull: " + ", ".join(stage for stage, _ in stages))
    code = external(["dvc", "pull", *[stage for stage, _ in stages]])
    if code:
        logger.error("dvc pull failed: check the remote with `roadvision-gpu check`")
        return code
    for _, archive in stages:
        code = data_cli.main(["restore", "--archive", str(archive)])
        if code:
            return code
    return verify(settings, args, external)


def _present(tiles: bool) -> list[bool]:
    """Quick verification of each dataset `pull` would fetch (no checksum of every file)."""
    present = [data_cli.main(["verify", "--quick"]) == 0]
    if tiles:
        present.append(present[0] and data_cli.main(["verify", "--tiles", "--quick"]) == 0)
    return present


def verify(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    code = data_cli.main(["verify"])
    if code == 0 and args.tiles:
        code = data_cli.main(["verify", "--tiles"])
    return code


def list_experiments(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    for code, names in REGISTRY:
        for name in names:
            print(f"{code:<4} {name:<30} {load_row(code, name, settings, 'val').status}")
    return 0


def _config_path(settings: Settings, code: str, size: str | None) -> Path:
    name = resolve(code, settings, size)
    return settings.project_root / "configs" / "train" / f"{name}.yaml"


def train(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    if args.experiment.upper() == "E0" and not args.allow_reference:
        logger.error(
            "E0 is the reference baseline already trained on Colab (full training split, "
            "batch 16): copy its run folder instead of retraining it (docs/HANDOFF.md). "
            "Pass --allow-reference to train it anyway."
        )
        return 2
    config = _config_path(settings, args.experiment, args.model)
    command = ["run", "--config", str(config.relative_to(settings.project_root))]
    for flag, value in (("--device", args.device), ("--batch", args.batch),
                        ("--workers", args.workers), ("--session-hours", args.session_hours)):  # fmt: skip
        if value is not None:
            command += [flag, str(value)]
    if args.restart:
        command.append("--restart")
    print("roadvision-train " + " ".join(command))
    if args.dry_run:
        return 0
    return train_cli.main(command)


def evaluate(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    config = _config_path(settings, args.experiment, args.model)
    command = ["evaluate", "--config", str(config), "--split", args.split]
    if args.device is not None:
        command += ["--device", args.device]
    return train_cli.main(command)


def report(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    return train_cli.main(["report", "--split", args.split, "--out", "reports/experiments"])


def export(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    names = []
    for code in args.experiments or []:
        try:
            names.append(resolve(code, settings, None))
        except ReportError:
            names.append(code)  # already a run folder name
    return train_cli.main(["export", *(["--experiments", *names] if names else [])])


def check(settings: Settings, args: argparse.Namespace, external: Runner) -> int:
    return env_check.main(["--train"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roadvision-gpu", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check this machine before training").set_defaults(handler=check)
    for name, handler, text in (
        ("pull", pull, "dvc pull + unpack + verify the packaged dataset"),
        ("verify", verify, "verify the local dataset(s)"),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("--tiles", action="store_true", help="also the tiled dataset (E4)")
        if name == "pull":
            command.add_argument(
                "--if-needed",
                action="store_true",
                help="skip each dataset that is already unpacked and matches dvc.lock",
            )
        command.set_defaults(handler=handler)
    sub.add_parser("list", help="experiments and their status").set_defaults(handler=list_experiments)  # fmt: skip

    run = sub.add_parser("train", help="train one experiment by code (E1, E2, E3, ...)")
    run.add_argument("experiment", help="E0, E1, E2, E3, E4, E5a, E5b or A1")
    run.add_argument("--model", choices=["n", "s"], help="force the YOLO11 size for E3-E5")
    run.add_argument("--device")
    run.add_argument("--batch", type=int)
    run.add_argument("--workers", type=int)
    run.add_argument("--session-hours", type=float)
    run.add_argument("--restart", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="print the command only")
    run.add_argument("--allow-reference", action="store_true", help=argparse.SUPPRESS)
    run.set_defaults(handler=train)

    ev = sub.add_parser("evaluate", help="whole-image metrics of a trained experiment")
    ev.add_argument("experiment")
    ev.add_argument("--model", choices=["n", "s"])
    ev.add_argument("--split", default="val", choices=["val", "test"])
    ev.add_argument("--device")
    ev.set_defaults(handler=evaluate)

    rep = sub.add_parser("report", help="comparison table -> reports/experiments/README.md")
    rep.add_argument("--split", default="val", choices=["val", "test"])
    rep.set_defaults(handler=report)

    exp = sub.add_parser("export", help="zip runs and the MLflow store to send back")
    exp.add_argument("experiments", nargs="*", help="codes or run names (default: all)")
    exp.set_defaults(handler=export)
    return parser


def main(argv: Sequence[str] | None = None, external: Runner = run_external) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = get_settings()
    except (ValidationError, ProjectRootNotFoundError) as exc:
        setup_logging()
        logger.error(f"invalid settings: {exc}")
        return 2
    setup_logging(settings.log_level, settings.log_format)
    try:
        return int(args.handler(settings, args, external))
    except ReportError as exc:
        logger.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
