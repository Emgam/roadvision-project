"""RoadVision dataset preparation: download, validate and convert RDD2022.

    roadvision-data download [--countries ...] [--force]
    roadvision-data validate [--countries ...] [--workers N] [--strict]
    roadvision-data convert  [--workers N]
    roadvision-data package  [--out FILE]
    roadvision-data restore  --archive FILE [--dest DIR]

download, validate and convert are the DVC pipeline stages (see ``dvc.yaml``), run with
``dvc repro``. package/restore move the finished dataset to another machine (Colab).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from roadvision.data.convert import ConversionError, convert_dataset
from roadvision.data.dataset_report import write_conversion_report
from roadvision.data.download import DownloadError, ExtractionError, prepare_countries
from roadvision.data.package import PackageError, package_dataset, restore_dataset
from roadvision.data.plots import make_figures
from roadvision.data.report import render_markdown, write_issues, write_json, write_tables
from roadvision.data.samples import make_near_duplicate_sheet, make_sample_grids
from roadvision.data.stats import compute_statistics, summarize_validation, valid_boxes
from roadvision.data.validate import DatasetStructureError, Severity, validate_dataset
from roadvision.training.dataset import DatasetError, describe_dataset
from roadvision.utils.config import ConfigError, DataConfig, load_data_config
from roadvision.utils.log import get_logger, setup_logging
from roadvision.utils.paths import ProjectRootNotFoundError, remove_tree, write_text_lf
from roadvision.utils.settings import Settings, get_settings

logger = get_logger("roadvision.data")


def _countries(config: DataConfig, requested: Sequence[str] | None) -> tuple[str, ...]:
    if not requested:
        return config.country_names
    unknown = sorted(set(requested) - set(config.country_names))
    if unknown:
        raise ConfigError(
            f"unknown countries {unknown}; configured: {', '.join(config.country_names)}"
        )
    return tuple(c for c in config.country_names if c in requested)  # config order


def run_download(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    countries = _countries(config, args.countries)
    results = prepare_countries(config, settings.archive_path, countries, force=args.force)
    for r in results:
        state = (
            "kept existing folder" if r.extracted_files is None else f"{r.extracted_files} files"
        )
        logger.info(f"{r.country}: {'downloaded' if r.downloaded else 'cached archive'}, {state}")
    return 0


def run_validate(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    countries = _countries(config, args.countries)
    workers = args.workers or settings.workers
    start = time.perf_counter()
    result = validate_dataset(config, countries, workers=workers)

    summary = summarize_validation(result)
    stats = compute_statistics(result, config)
    reports_dir = Path(config.reports_dir)
    if reports_dir.exists():  # stale figures from a previous run must not survive
        remove_tree(reports_dir)

    write_tables(result, Path(config.interim_dir))
    write_issues(result, reports_dir / "issues.csv")
    write_json(reports_dir / "validation_summary.json", summary)
    write_json(reports_dir / "dataset_stats.json", stats)
    figures = make_figures(config, stats, valid_boxes(result), reports_dir / "figures")
    markdown = render_markdown(config, summary, stats, figures, reports_dir)
    write_text_lf(reports_dir / "README.md", markdown)

    totals = summary["totals"]
    errors = sum(1 for i in result.issues if i.severity is Severity.ERROR)
    logger.info(
        f"validated {totals['images_found']} images in {time.perf_counter() - start:.0f}s: "
        f"{totals['usable_images']} usable, {totals['valid_objects']} valid objects, "
        f"{errors} error-level issues. Report: {reports_dir / 'README.md'}"
    )
    mismatched = [c for c, s in summary["countries"].items() if s["matches_expected"] is False]
    if mismatched:
        logger.warning(f"image counts differ from the paper for: {', '.join(mismatched)}")
    if args.strict and errors:
        logger.error("--strict: error-level issues found")
        return 1
    return 0


def run_convert(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    start = time.perf_counter()
    result = convert_dataset(config, workers=args.workers or settings.workers)
    report_dir = Path(config.conversion.report_dir)
    remove_tree(report_dir)  # stale samples from a previous run must not survive
    samples = make_sample_grids(config, result.root, result.entries, report_dir / "samples")
    sheet = make_near_duplicate_sheet(
        config,
        result.root,
        result.entries,
        result.near_duplicates,
        report_dir / "near_duplicates.jpg",
    )
    summary = write_conversion_report(config, result, samples, report_dir, sheet)

    splits = summary["splits"]
    logger.info(
        f"converted {len(result.entries)} images in {time.perf_counter() - start:.0f}s: "
        + ", ".join(f"{s} {v['images']} ({v['image_share']:.1%})" for s, v in splits.items())
        + f". Dataset: {result.root / 'dataset.yaml'}. Report: {report_dir / 'README.md'}"
    )
    empty = [s for s, v in splits.items() if v["images"] == 0]
    if empty:
        logger.warning(f"empty split(s): {', '.join(empty)}")
    return 0


def run_package(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    root = Path(config.processed_dir)
    info = describe_dataset(root / "dataset.yaml", settings.project_root)
    identity = {
        "name": root.name,
        "manifest_md5": info.manifest_md5,
        "dvc_md5": info.dvc_md5,
        "images": info.images,
    }
    out = (
        Path(args.out)
        if args.out
        else settings.project_root / "data" / "export" / f"{root.name}.zip"
    )
    result = package_dataset(root, out.resolve(), identity)
    logger.info(
        f"{result.archive} ({result.size_bytes / 1e9:.2f} GB, {result.files} files), "
        f"MD5 {result.md5}. Upload it together with {result.archive.name}.json."
    )
    return 0


def run_restore(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    destination = Path(args.dest) if args.dest else Path(config.processed_dir).parent
    root = restore_dataset(Path(args.archive), destination.resolve(), args.md5)
    logger.info(f"dataset ready: {root / 'dataset.yaml'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roadvision-data", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser(
        "download", help="download the official archive and extract each country"
    )
    download.add_argument("--countries", nargs="+", metavar="NAME", help="subset of countries")
    download.add_argument("--force", action="store_true", help="re-extract existing folders")
    download.set_defaults(handler=run_download)

    validate = sub.add_parser("validate", help="validate the raw data and write the report")
    validate.add_argument("--countries", nargs="+", metavar="NAME", help="subset of countries")
    validate.add_argument("--workers", type=int, default=0, help="processes (0 = settings)")
    validate.add_argument(
        "--strict", action="store_true", help="exit with code 1 on any error-level issue"
    )
    validate.set_defaults(handler=run_validate)

    convert = sub.add_parser("convert", help="build the YOLO dataset and its split report")
    convert.add_argument("--workers", type=int, default=0, help="processes (0 = settings)")
    convert.set_defaults(handler=run_convert)

    package = sub.add_parser("package", help="zip the YOLO dataset for another machine")
    package.add_argument("--out", help="archive path (default: data/export/rdd2022_yolo.zip)")
    package.set_defaults(handler=run_package)

    restore = sub.add_parser("restore", help="verify and unpack a packaged dataset")
    restore.add_argument("--archive", required=True, help="the .zip made by `package`")
    restore.add_argument("--dest", help="parent folder (default: data/processed)")
    restore.add_argument("--md5", help="expected MD5 (default: read from <archive>.json)")
    restore.set_defaults(handler=run_restore)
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
        config = load_data_config(settings=settings)
        return args.handler(config, settings, args)
    except (
        ConfigError,
        ConversionError,
        DatasetError,
        DatasetStructureError,
        DownloadError,
        ExtractionError,
        PackageError,
    ) as exc:
        logger.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
