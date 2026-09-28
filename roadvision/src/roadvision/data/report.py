"""Write validation outputs: interim tables (for Phase 3) and the committed report.

All outputs are deterministic (sorted rows, no timestamps), so re-running validation on
the same data produces byte-identical files and DVC/Git only show real changes.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from roadvision.data.validate import IssueCode, ValidationResult
from roadvision.utils.config import DataConfig

IMAGE_COLUMNS = (
    "country",
    "stem",
    "image_file",
    "annotation_file",
    "width",
    "height",
    "mode",
    "format",
    "exif_orientation",
    "md5",
    "dhash",
    "jpeg_eoi",
    "xml_width",
    "xml_height",
    "n_objects",
    "n_valid_objects",
    "usable",
    "issues",
)
OBJECT_COLUMNS = (
    "country",
    "stem",
    "index",
    "label",
    "class_id",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "valid",
    "issues",
)
ISSUE_COLUMNS = ("country", "stem", "object_index", "severity", "code", "detail")

# How the conversion (Phase 3) is expected to treat each issue. Shown in the report so the
# decision is visible before any data is converted.
PHASE3_HANDLING: dict[IssueCode, str] = {
    IssueCode.IMAGE_UNREADABLE: "exclude image",
    IssueCode.IMAGE_TRUNCATED: "exclude, or repair a copy (decided on real counts)",
    IssueCode.MISSING_ANNOTATION: "exclude image",
    IssueCode.MISSING_IMAGE: "ignore annotation",
    IssueCode.AMBIGUOUS_IMAGE: "exclude extra file",
    IssueCode.ANNOTATION_UNPARSEABLE: "exclude image",
    IssueCode.SIZE_MISMATCH: "use real image size",
    IssueCode.SIZE_MISSING: "use real image size",
    IssueCode.JPEG_MISSING_EOI: "repair a copy so Ultralytics never rewrites raw data",
    IssueCode.EXIF_ROTATED: "inspect samples, then decide",
    IssueCode.NON_RGB_MODE: "none (loader converts)",
    IssueCode.DUPLICATE_IMAGE: "keep duplicates in the same split",
    IssueCode.FILENAME_FIELD_MISMATCH: "none (pairing uses file names)",
    IssueCode.UNEXPECTED_FILE: "none",
    IssueCode.NO_OBJECTS: "keep as background image (share decided in Phase 3)",
    IssueCode.COUNT_MISMATCH: "investigate before converting",
    IssueCode.MISSING_LABEL: "drop object",
    IssueCode.MISSING_BNDBOX: "drop object",
    IssueCode.INVALID_COORDINATES: "drop object",
    IssueCode.UNKNOWN_LABEL: "drop object",
    IssueCode.DEGENERATE_BOX: "drop object",
    IssueCode.OUTSIDE_IMAGE: "drop object",
    IssueCode.OUT_OF_BOUNDS: "clip to image",
    IssueCode.TINY_BOX: "keep (threshold revisited after Phase 3 samples)",
    IssueCode.DUPLICATE_BOX: "keep one",
}


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ";".join(str(v) for v in value)
    return str(value)


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([_cell(v) for v in row] for row in rows)
    return path


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_tables(result: ValidationResult, interim_dir: Path) -> list[Path]:
    """Per-image and per-object tables: the contract between validation and conversion."""
    images = sorted(result.images, key=lambda r: (r.country, r.stem))
    objects = sorted(result.objects, key=lambda o: (o.country, o.stem, o.index))
    return [
        write_csv(
            interim_dir / "images.csv",
            IMAGE_COLUMNS,
            ([getattr(r, c) for c in IMAGE_COLUMNS] for r in images),
        ),
        write_csv(
            interim_dir / "objects.csv",
            OBJECT_COLUMNS,
            ([getattr(o, c) for c in OBJECT_COLUMNS] for o in objects),
        ),
    ]


def write_issues(result: ValidationResult, path: Path) -> Path:
    return write_csv(
        path,
        ISSUE_COLUMNS,
        (
            (i.country, i.stem, i.object_index, i.severity.value, i.code.value, i.detail)
            for i in result.issues
        ),
    )


# --------------------------------------------------------------------------- markdown report
def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows]
    return [*lines, ""]


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "**no**"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def render_markdown(
    config: DataConfig,
    summary: dict[str, Any],
    stats: dict[str, Any],
    figures: Sequence[Path],
    reports_dir: Path,
) -> str:
    countries = list(summary["countries"])
    out = [
        f"# {config.name} dataset validation report",
        "",
        "> Generated by `roadvision-data validate`. Do not edit by hand: re-run the command.",
        "",
        f"Countries included: {', '.join(countries)}.",
        "",
        "## Completeness",
        "",
    ]
    out += _table(
        [
            "country",
            "images",
            "paper",
            "match",
            "annotations",
            "usable",
            "objects",
            "valid objects",
        ],
        (
            [
                c,
                s["images_found"],
                s["expected_images"],
                s["matches_expected"],
                s["annotations_found"],
                s["usable_images"],
                s["objects"],
                s["valid_objects"],
            ]
            for c, s in summary["countries"].items()
        ),
    )
    totals = summary["totals"]
    out += [
        f"**Total:** {totals['images_found']:,} images, {totals['usable_images']:,} usable, "
        f"{totals['valid_objects']:,} valid objects in usable images (out of {totals['objects']:,} "
        "annotated). "
        f"Exact duplicate groups: {summary['exact_duplicates']['groups']:,} "
        f"({summary['exact_duplicates']['images']:,} images).",
        "",
        "## Issues",
        "",
    ]
    if summary["issues"]:
        out += _table(
            ["severity", "code", "count", "meaning", "planned handling (Phase 3)"],
            (
                [
                    v["severity"],
                    f"`{code}`",
                    v["total"],
                    v["description"],
                    PHASE3_HANDLING[IssueCode(code)],
                ]
                for code, v in summary["issues"].items()
            ),
        )
        out += ["Every occurrence is listed in [`issues.csv`](issues.csv).", ""]
    else:
        out += ["No issues found.", ""]

    out += ["## Class distribution", ""]
    out += _table(
        ["country", *(f"{c.code} {c.display_name}" for c in config.classes)],
        ([c, *stats["class_counts"][c].values()] for c in [*countries, "total"]),
    )
    if stats["other_labels"]:
        out += ["Labels outside the configured classes (excluded from training):", ""]
        out += _table(
            ["label", *countries],
            (
                [label, *(counts.get(c, 0) for c in countries)]
                for label, counts in stats["other_labels"].items()
            ),
        )

    out += ["## Images", ""]
    out += _table(
        ["country", "usable", "background", "objects / image", "resolutions (WxH: count)"],
        (
            [
                c,
                s["usable"],
                s["background"],
                s["objects_per_image"]["mean"],
                ", ".join(f"{k}: {v:,}" for k, v in s["resolutions"].items()),
            ]
            for c, s in stats["images"].items()
        ),
    )

    out += ["## Box geometry", "", "Shorter box side in original pixels (after clipping):", ""]
    out += _table(
        ["class", "boxes", "p5", "p25", "median", "p75", "p95"],
        (
            [
                f"{spec.code} {spec.display_name}",
                *(
                    [d["n"], d["p5"], d["p25"], d["p50"], d["p75"], d["p95"]]
                    if (d := stats["boxes_by_class"][spec.name]["shorter_side_px"])
                    else [0, None, None, None, None, None]
                ),
            ]
            for spec in config.classes
        ),
    )

    section = stats["small_after_resize"]
    out += [
        "## Boxes that become tiny at training resolution",
        "",
        f"Share of boxes whose shorter side falls below {section['threshold_px']:g} px once the "
        "image's long side is resized to `imgsz`:",
        "",
    ]
    sizes = list(section["imgsz"])
    out += _table(
        ["country", *(f"imgsz {s}" for s in sizes)],
        ([c, *(_pct(section["imgsz"][s]["by_country"].get(c)) for s in sizes)] for c in countries),
    )
    out += _table(
        ["class", *(f"imgsz {s}" for s in sizes)],
        (
            [
                f"{spec.code} {spec.display_name}",
                *(_pct(section["imgsz"][s]["by_class"].get(spec.name)) for s in sizes),
            ]
            for spec in config.classes
        ),
    )

    coords = stats["coordinates"]
    out += [
        "## Coordinate convention hints",
        "",
        f"Of {coords['valid_boxes']:,} valid boxes: {coords['xmin_at_0']:,} start at x=0, "
        f"{coords['ymin_at_0']:,} at y=0, {coords['xmax_at_width']:,} end at x=width, "
        f"{coords['ymax_at_height']:,} at y=height; {coords['non_integer']:,} coordinates are "
        "non-integer. Used in Phase 3 to decide between 0-based and 1-based VOC pixels.",
        "",
        "## Figures",
        "",
    ]
    out += [f"![{p.stem}]({p.relative_to(reports_dir).as_posix()})\n" for p in figures]
    return "\n".join(out).rstrip() + "\n"
