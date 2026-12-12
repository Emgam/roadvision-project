"""RoadVision dataset preparation: download, validate and convert RDD2022.

    roadvision-data download [--countries ...] [--force]
    roadvision-data validate [--countries ...] [--workers N] [--strict]
    roadvision-data convert  [--workers N]
    roadvision-data subset      [--name NAME ...]
    roadvision-data protocols   [--name NAME ...]
    roadvision-data tile        [--workers N]
    roadvision-data tile-report
    roadvision-data package     [--tiles] [--out FILE]
    roadvision-data restore     --archive FILE [--dest DIR]
    roadvision-data verify      [--archive FILE] [--tiles] [--quick]
    roadvision-data inspect     [--subset dev50] [--json FILE]   # recount, read-only

download, validate, convert, subset, protocols, tile, package and package_tiles are the DVC
pipeline stages (see ``dvc.yaml``), run with ``dvc repro``. Another machine gets the
datasets with ``dvc pull package package_tiles``, unpacks them with ``restore`` and proves
them unmodified with ``verify``. ``tile-report`` writes the box-size comparison of the
tiling settings from the converted dataset alone (no raw images needed).
"""

from __future__ import annotations

import argparse
import json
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
from roadvision.data.protocols import ProtocolError, build_protocol
from roadvision.data.report import render_markdown, write_issues, write_json, write_tables
from roadvision.data.samples import make_near_duplicate_sheet, make_sample_grids
from roadvision.data.stats import compute_statistics, summarize_validation, valid_boxes
from roadvision.data.subset import SubsetError, build_subset
from roadvision.data.tiling import (
    TilingError,
    box_size_report,
    build_tiles,
    write_box_sizes,
    write_report,
)
from roadvision.data.validate import DatasetStructureError, Severity, validate_dataset
from roadvision.data.verify import (
    inspect_subset,
    render,
    render_inspection,
    verify_dataset,
    verify_tiles,
)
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


def run_subset(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    names = args.name or list(config.subsets)
    if not names:
        logger.warning("no subsets configured (`subsets:` in the data config)")
    for name in names:
        result = build_subset(config, name)
        low, high = result.summary["object_share_range"] or (None, None)
        logger.info(
            f"subset {name}: {result.selected}/{result.total} training images "
            f"({result.selected / result.total:.1%}); objects kept per country and class "
            f"{low:.1%}-{high:.1%}; val/test unchanged. Files: {result.directory}"
        )
    return 0


def run_protocols(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    names = args.name or list(config.protocols)
    if not names:
        logger.warning("no protocols configured (`protocols:` in the data config)")
    for name in names:
        result = build_protocol(config, name)
        splits = result.summary["splits"]
        logger.info(
            f"protocol {name} ({result.summary['split_id']}, EXPERIMENTAL): "
            + ", ".join(f"{s} {v['images']} ({v['image_share']:.1%})" for s, v in splits.items())
            + f"; groups spanning splits: {result.summary['leakage_audit']['groups_spanning_splits']}"
            + f". Files: {result.directory}"
        )
    return 0


def _tiling(config: DataConfig) -> None:
    if config.tiling is None:
        raise TilingError("no `tiling` section in the data config")


def run_tile(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    _tiling(config)
    start = time.perf_counter()
    summary = build_tiles(config, workers=args.workers or settings.workers)
    readme = write_report(summary, config)
    logger.info(
        f"{summary['tiles']} tiles from {summary['decisions'].get('tiled', 0)} images in "
        f"{time.perf_counter() - start:.0f}s; boxes lost per class "
        f"{summary['boxes_lost_by_class']}. Report: {readme}"
    )
    return 0


def run_tile_report(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    _tiling(config)
    assert config.tiling is not None
    path = write_box_sizes(box_size_report(config), config)
    logger.info(f"box-size comparison written to {path}")
    return 0


def default_archive(config: DataConfig, settings: Settings, tiles: bool = False) -> Path:
    root = Path(config.tiling.output_dir) if tiles and config.tiling else Path(config.processed_dir)
    return settings.project_root / "data" / "export" / f"{root.name}.zip"


def run_verify(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    if args.tiles:
        _tiling(config)
        assert config.tiling is not None
        archive = (
            Path(args.archive).resolve()
            if args.archive
            else default_archive(config, settings, True)
        )
        checks = verify_tiles(
            Path(config.tiling.output_dir),
            Path(config.processed_dir),
            settings.project_root,
            archive=archive,
            quick=args.quick,
        )
    else:
        archive = (
            Path(args.archive).resolve() if args.archive else default_archive(config, settings)
        )
        checks = verify_dataset(
            Path(config.processed_dir),
            settings.project_root,
            archive=archive,
            subsets={name: Path(config.subsets_dir) / name for name in config.subsets},
            protocols={name: Path(config.protocols_dir) / name for name in config.protocols},
            quick=args.quick,
        )
    print(render(checks))
    return 2 if any(c.status == "fail" for c in checks) else 0


def run_inspect(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    if args.subset not in config.subsets:
        raise SubsetError(
            f"unknown subset {args.subset!r}; configured: {', '.join(config.subsets)}"
        )
    info = inspect_subset(
        Path(config.processed_dir),
        Path(config.subsets_dir) / args.subset,
        [config.class_names[k] for k in sorted(config.class_names)],
    )
    print(render_inspection(info))
    if args.json:
        Path(args.json).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return 0 if info["ok"] else 2


def run_package(config: DataConfig, settings: Settings, args: argparse.Namespace) -> int:
    if args.tiles:
        _tiling(config)
        assert config.tiling is not None
        root = Path(config.tiling.output_dir)
    else:
        root = Path(config.processed_dir)
    info = describe_dataset(root / "dataset.yaml", settings.project_root)
    identity = {
        "name": root.name,
        "manifest_md5": info.manifest_md5,
        "dvc_md5": info.dvc_md5,
        "images": info.images,
    }
    if args.tiles:
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        identity["source_manifest_md5"] = summary["source_manifest_md5"]
    out = Path(args.out) if args.out else default_archive(config, settings, args.tiles)
    result = package_dataset(root, out.resolve(), identity)
    logger.info(
        f"{result.archive} ({result.size_bytes / 1e9:.2f} GB, {result.files} files), "
        f"MD5 {result.md5}, with {result.archive.name}.json and {result.archive.stem}.files.md5. "
        "Share them with `dvc push package`."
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

    subset = sub.add_parser("subset", help="select the development subsets of the training split")
    subset.add_argument(
        "--name", nargs="+", metavar="NAME", help="subsets (default: all configured)"
    )
    subset.set_defaults(handler=run_subset)

    protocols = sub.add_parser("protocols", help="build the experimental alternative splits")
    protocols.add_argument(
        "--name", nargs="+", metavar="NAME", help="protocols (default: all configured)"
    )
    protocols.set_defaults(handler=run_protocols)

    tile = sub.add_parser("tile", help="cut high-resolution images into training tiles")
    tile.add_argument("--workers", type=int, default=0, help="processes (0 = settings)")
    tile.set_defaults(handler=run_tile)

    tile_report = sub.add_parser(
        "tile-report", help="box sizes at 640/960 vs tiled input (no raw images needed)"
    )
    tile_report.set_defaults(handler=run_tile_report)

    package = sub.add_parser("package", help="zip the YOLO dataset for another machine")
    package.add_argument("--tiles", action="store_true", help="package the tiled dataset")
    package.add_argument("--out", help="archive path (default: data/export/<dataset>.zip)")
    package.set_defaults(handler=run_package)

    restore = sub.add_parser("restore", help="verify and unpack a packaged dataset")
    restore.add_argument("--archive", required=True, help="the .zip made by `package`")
    restore.add_argument("--dest", help="parent folder (default: data/processed)")
    restore.add_argument("--md5", help="expected MD5 (default: read from <archive>.json)")
    restore.set_defaults(handler=run_restore)

    verify = sub.add_parser("verify", help="prove the local dataset is the approved version")
    verify.add_argument("--archive", help="the dataset zip (default: data/export/<dataset>.zip)")
    verify.add_argument("--tiles", action="store_true", help="verify the tiled dataset")
    verify.add_argument(
        "--quick", action="store_true", help="skip the zip MD5 and the per-file checksums"
    )
    verify.set_defaults(handler=run_verify)

    inspect = sub.add_parser(
        "inspect", help="recount a subset from the files: images, boxes, classes, countries, size"
    )
    inspect.add_argument("--subset", default="dev50", help="configured subset (default: dev50)")
    inspect.add_argument("--json", help="also write the numbers to this JSON file")
    inspect.set_defaults(handler=run_inspect)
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
        ProtocolError,
        SubsetError,
        TilingError,
    ) as exc:
        logger.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
