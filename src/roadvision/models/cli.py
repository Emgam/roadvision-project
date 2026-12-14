"""``roadvision-model``: export a versioned checkpoint to ONNX and benchmark it.

    roadvision-model export    --checkpoint models/checkpoints/<experiment> [--out DIR] [--opset N]
    roadvision-model benchmark --checkpoint models/checkpoints/<experiment> [--onnx FILE]
                               [--images 200] [--split val | --images-dir DIR] [--warmup 3]
                               [--threads N] [--out reports/benchmark]
    roadvision-model register  --checkpoint models/checkpoints/<experiment> [--onnx FILE]
                               [--name roadvision-detector] [--alias champion]

``export`` writes ``models/onnx/<experiment>/model.onnx`` and ``model_card.json``; version
them with ``dvc add models/onnx/<experiment>``. ``benchmark`` times PyTorch against ONNX
Runtime on the CPU and writes ``reports/benchmark/<experiment>.json`` and ``.md``.
Accuracy of the ONNX model on a whole split: ``roadvision-train evaluate --onnx FILE``.
``register`` adds the ONNX file to the MLflow Model Registry as a version of
``roadvision-detector``, attached to its training run, and moves the alias to it.
Exit codes: 0 done, 2 error.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from roadvision.models.benchmark import onnx_backend, run_benchmark, torch_backend, write_report
from roadvision.models.export import (
    CARD_NAME,
    MODEL_NAME,
    ONNX_DIR,
    ExportError,
    export_onnx,
    read_checkpoint,
)
from roadvision.models.onnx_detector import OnnxDetector, OnnxModelError
from roadvision.training.tracking import MirrorBusyError
from roadvision.utils.config import load_data_config
from roadvision.utils.log import get_logger, setup_logging
from roadvision.utils.paths import resolve_path
from roadvision.utils.settings import Settings, get_settings

logger = get_logger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _checkpoint(settings: Settings, value: str) -> Path:
    return resolve_path(Path(value), settings.project_root)


def export_command(settings: Settings, args: argparse.Namespace) -> int:
    checkpoint = _checkpoint(settings, args.checkpoint)
    out = (
        resolve_path(Path(args.out), settings.project_root)
        if args.out
        else settings.project_root / ONNX_DIR / checkpoint.name
    )
    result = export_onnx(checkpoint, out, opset=args.opset)
    logger.info(
        f"{result.model} ({result.info['bytes'] / 1e6:.1f} MB, input {result.info['input']['shape']}, "
        f"{len(result.info['classes'])} classes) and {CARD_NAME}. Version them with:\n"
        f"  dvc add {out.relative_to(settings.project_root).as_posix() if out.is_relative_to(settings.project_root) else out}"
    )
    return 0


def benchmark_images(settings: Settings, args: argparse.Namespace) -> list[Path]:
    if args.images_dir:
        folder = Path(args.images_dir)
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        config = load_data_config(settings=settings)
        folder = Path(config.processed_dir) / "images" / args.split
        files = sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ExportError(f"no images in {folder}")
    step = max(1, len(files) // args.images)  # spread over the sorted names (= countries)
    return files[::step][: args.images]


def benchmark_command(settings: Settings, args: argparse.Namespace) -> int:
    checkpoint = _checkpoint(settings, args.checkpoint)
    info = read_checkpoint(checkpoint)
    onnx_path = (
        Path(args.onnx)
        if args.onnx
        else settings.project_root / ONNX_DIR / checkpoint.name / MODEL_NAME
    )
    detector = OnnxDetector.load(onnx_path, threads=args.threads)
    images = benchmark_images(settings, args)
    thresholds = {"conf": args.conf, "iou": 0.7, "max_det": 300}
    backends = {
        "pytorch": (
            torch_backend(checkpoint / "best.pt", imgsz=int(info["imgsz"]), **thresholds),
            (checkpoint / "best.pt").stat().st_size,
        ),
        "onnxruntime": (onnx_backend(detector, **thresholds), onnx_path.stat().st_size),
    }
    report = run_benchmark(images, backends, warmup=args.warmup)
    report.update(
        {
            "checkpoint": checkpoint.name,
            "onnx": onnx_path.name,
            "imgsz": detector.imgsz,
            "thresholds": thresholds,
            "threads": args.threads or "onnxruntime default",
        }
    )
    out = resolve_path(Path(args.out), settings.project_root)
    json_path, md_path = write_report(report, out, checkpoint.name)
    print(md_path.read_text(encoding="utf-8"))
    logger.info(f"benchmark written to {json_path} and {md_path}")
    return 0


def register_command(settings: Settings, args: argparse.Namespace) -> int:
    from roadvision.models.registry import register_onnx

    checkpoint = _checkpoint(settings, args.checkpoint)
    onnx_path = (
        resolve_path(Path(args.onnx), settings.project_root)
        if args.onnx
        else settings.project_root / ONNX_DIR / checkpoint.name / MODEL_NAME
    )
    result = register_onnx(settings, checkpoint, onnx_path, name=args.name, alias=args.alias)
    what = "registered as new" if result.created else "already registered as"
    logger.info(
        f"{onnx_path.name} {what} {result.name} version {result.version}, alias "
        f"'{result.alias}' (run {result.run_id}, sha256 {result.sha256[:12]}). "
        "See it under Models in the MLflow UI (roadvision-train ui)."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roadvision-model",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser(
        "export", help="checkpoint -> models/onnx/<experiment>/model.onnx + model card"
    )
    export.add_argument(
        "--checkpoint", required=True, help="models/checkpoints/<experiment> (best.pt + model.json)"
    )
    export.add_argument("--out", help="output folder (default: models/onnx/<experiment>)")
    export.add_argument("--opset", type=int, help="ONNX opset (default: Ultralytics' choice)")
    export.set_defaults(handler=export_command)

    bench = sub.add_parser("benchmark", help="PyTorch vs ONNX Runtime on the CPU, same images")
    bench.add_argument("--checkpoint", required=True, help="models/checkpoints/<experiment>")
    bench.add_argument("--onnx", help="ONNX file (default: models/onnx/<experiment>/model.onnx)")
    bench.add_argument("--images", type=int, default=200, help="number of images (default 200)")
    bench.add_argument(
        "--split", default="val", choices=["val", "test"], help="dataset split to take them from"
    )
    bench.add_argument("--images-dir", help="a folder of images instead of the dataset")
    bench.add_argument("--warmup", type=int, default=3, help="runs not timed (default 3)")
    bench.add_argument(
        "--threads", type=int, default=0, help="ONNX Runtime threads (0: its default)"
    )
    bench.add_argument(
        "--conf", type=float, default=0.25, help="confidence threshold (default 0.25)"
    )
    bench.add_argument("--out", default="reports/benchmark", help="report folder")
    bench.set_defaults(handler=benchmark_command)

    register = sub.add_parser("register", help="ONNX export -> MLflow Model Registry version")
    register.add_argument("--checkpoint", required=True, help="models/checkpoints/<experiment>")
    register.add_argument("--onnx", help="ONNX file (default: models/onnx/<experiment>/model.onnx)")
    register.add_argument("--name", default="roadvision-detector", help="registered model name")
    register.add_argument("--alias", default="champion", help="alias moved to this version")
    register.set_defaults(handler=register_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_format)  # without it, success is silent
    try:
        return int(args.handler(settings, args))
    except (ExportError, OnnxModelError, FileNotFoundError, ValueError, MirrorBusyError) as exc:
        logger.error(str(exc))
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
