"""Report of the ``convert`` stage: selection, split balance, leakage safeguards, samples.

Written to ``conversion.report_dir`` and committed to Git, so the evidence behind the
dataset is reviewable without the data itself. Outputs are deterministic.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from roadvision.data.convert import ConversionResult
from roadvision.data.report import write_csv, write_json
from roadvision.data.split import SPLITS
from roadvision.utils.config import DataConfig
from roadvision.utils.paths import write_text_lf


def _share(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def summarize(config: DataConfig, result: ConversionResult) -> dict[str, Any]:
    entries = result.entries
    selection = result.selection
    total = len(entries)

    excluded_reasons = Counter(reason for _, _, reason in selection.excluded)
    unknown = Counter()
    invalid = Counter()
    other = Counter()
    for reason, count in selection.dropped_objects.items():
        kind, _, detail = reason.partition(":")
        if kind == "unknown_label":
            unknown[detail] += count
        elif kind == "invalid":
            invalid[detail] += count
        else:
            other[reason] += count

    per_split = {}
    for split in SPLITS:
        members = [e for e in entries if e.split == split]
        per_split[split] = {
            "images": len(members),
            "image_share": _share(len(members), total),
            "background_images": sum(e.n_objects == 0 for e in members),
            "objects": sum(e.n_objects for e in members),
        }
    all_objects = sum(s["objects"] for s in per_split.values())
    for stats in per_split.values():
        stats["object_share"] = _share(stats["objects"], all_objects)

    images_by_country: dict[str, dict[str, int]] = {}
    for country in config.country_names:
        counts = Counter(e.split for e in entries if e.country == country)
        images_by_country[country] = {s: counts.get(s, 0) for s in SPLITS}

    objects_by_class: dict[str, dict[str, int]] = {}
    for spec in config.classes:
        objects_by_class[spec.name] = {
            s: sum(e.class_counts[spec.id] for e in entries if e.split == s) for s in SPLITS
        }

    resized = Counter(e.country for e in entries if e.resized)
    stored_sizes: dict[str, Counter[str]] = defaultdict(Counter)
    for e in entries:
        if e.resized:
            stored_sizes[e.country][
                f"{e.width}x{e.height} -> {e.stored_width}x{e.stored_height}"
            ] += 1

    return {
        "settings": {
            "split": config.split.model_dump(),
            "conversion": {
                k: v for k, v in config.conversion.model_dump().items() if k != "report_dir"
            },
        },
        "selection": {
            "images_in_tables": total + len(selection.excluded),
            "images_selected": total,
            "images_excluded": dict(sorted(excluded_reasons.items())),
            "objects_kept": selection.kept_objects,
            "objects_clipped_to_image": selection.clipped_objects,
            "objects_dropped": {
                "unknown_label": dict(sorted(unknown.items())),
                "invalid": dict(sorted(invalid.items())),
                **dict(sorted(other.items())),
            },
        },
        "splits": per_split,
        "images_by_country": images_by_country,
        "objects_by_class": objects_by_class,
        "grouping": asdict(result.grouping),
        "leakage_audit": result.audit,
        "near_duplicates_by_distance": result.near_duplicates_by_distance,
        "sequence_similarity": result.sequence,
        "resized": {
            "images": sum(resized.values()),
            "by_country": dict(sorted(resized.items())),
            "sizes": {c: dict(sorted(v.items())) for c, v in sorted(stored_sizes.items())},
        },
    }


# --------------------------------------------------------------------------- markdown
def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows]
    return [*lines, ""]


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.1%}"
    return str(value)


def _count_with_share(counts: dict[str, int]) -> list[str]:
    total = sum(counts.values())
    cells = [f"{counts[s]:,} ({counts[s] / total:.1%})" if total else "0" for s in SPLITS]
    return [*cells, f"{total:,}"]


def render_markdown(
    config: DataConfig,
    summary: dict[str, Any],
    samples: Sequence[Path],
    report_dir: Path,
    near_duplicate_sheet: Path | None = None,
) -> str:
    split_cfg = summary["settings"]["split"]
    conv_cfg = summary["settings"]["conversion"]
    sel = summary["selection"]
    ratios = " / ".join(f"{split_cfg[s]:.0%}" for s in SPLITS)
    out = [
        f"# {config.name} YOLO dataset report",
        "",
        "> Generated by `roadvision-data convert`. Do not edit by hand: re-run the command.",
        "",
        "## Settings",
        "",
    ]
    out += _table(
        ["setting", "value"],
        [
            ["split ratios (train / val / test)", ratios],
            ["seed", str(split_cfg["seed"])],
            ["block of consecutive image IDs", str(split_cfg["block_size"])],
            [
                "near-duplicate threshold (dHash bits)",
                str(split_cfg["near_duplicate_max_distance"]),
            ],
            ["max group size", str(split_cfg["max_group_size"])],
            ["excluded image issues", ", ".join(conv_cfg["exclude_image_issues"]) or "none"],
            ["max long side (px)", str(conv_cfg["max_long_side"])],
        ],
    )

    out += ["## Selection", ""]
    out += [
        f"{sel['images_selected']:,} of {sel['images_in_tables']:,} validated images enter the "
        f"dataset, with {sel['objects_kept']:,} objects "
        f"({sel['objects_clipped_to_image']:,} clipped at the image border).",
        "",
    ]
    if sel["images_excluded"]:
        out += _table(["excluded images: reason", "images"], sorted(sel["images_excluded"].items()))
        out += [
            "Every excluded image is listed in [`excluded_images.csv`](excluded_images.csv).",
            "",
        ]
    dropped = sel["objects_dropped"]
    rows = [[f"unknown label `{k}`", v] for k, v in dropped["unknown_label"].items()]
    rows += [[f"invalid: `{k}`", v] for k, v in dropped["invalid"].items()]
    rows += [
        [k.replace("_", " "), v]
        for k, v in dropped.items()
        if k not in ("unknown_label", "invalid")
    ]
    if rows:
        out += _table(["dropped objects: reason", "objects"], rows)

    out += ["## Split", ""]
    out += _table(
        ["split", "images", "share", "background images", "objects", "share"],
        [
            [
                s,
                v["images"],
                v["image_share"],
                v["background_images"],
                v["objects"],
                v["object_share"],
            ]
            for s, v in summary["splits"].items()
        ],
    )
    empty = [s for s, v in summary["splits"].items() if v["images"] == 0]
    if empty:
        out += [f"**Warning:** empty split(s): {', '.join(empty)}.", ""]
    out += ["Images per country:", ""]
    out += _table(
        ["country", *SPLITS, "total"],
        [[c, *_count_with_share(v)] for c, v in summary["images_by_country"].items()],
    )
    out += ["Objects per class:", ""]
    out += _table(
        ["class", *SPLITS, "total"],
        [
            [
                f"{spec.code} {spec.display_name}",
                *_count_with_share(summary["objects_by_class"][spec.name]),
            ]
            for spec in config.classes
        ],
    )

    grouping = summary["grouping"]
    audit = summary["leakage_audit"]
    block_size = split_cfg["block_size"]
    blocks = (
        f"blocks of {block_size} consecutive IDs" if block_size > 1 else "no ID blocks (disabled)"
    )
    out += [
        "## Leakage safeguards",
        "",
        f"Images were joined into {grouping['groups']:,} groups (largest: "
        f"{grouping['largest_group']} images) that never span two splits: {blocks}, "
        f"{grouping['exact_duplicate_sets']} set(s) "
        f"of byte-identical images, and {grouping['near_duplicate_links_merged']:,} "
        f"near-duplicate links out of {grouping['near_duplicate_pairs']:,} candidate pairs "
        f"({grouping['near_duplicate_links_skipped']:,} not merged because the group would "
        f"exceed {split_cfg['max_group_size']} images).",
        "",
    ]
    out += _table(["group size", "groups"], list(grouping["group_size_histogram"].items()))
    out += _table(
        ["audit (0 = no leakage)", "count"],
        [[k.replace("_", " "), v] for k, v in audit.items()],
    )
    by_distance = summary["near_duplicates_by_distance"]
    if by_distance:
        out += ["Near-duplicate candidates by dHash distance (bits of 64):", ""]
        out += _table(
            ["distance", "candidate pairs", "spanning splits"],
            [[d, v["pairs"], v["spanning_splits"]] for d, v in by_distance.items()],
        )
    if near_duplicate_sheet is not None:
        out += [
            "Example pairs: the closest pairs still spanning two splits, then the most distant "
            "pairs the threshold accepts. They should look like the same scene; if the "
            "borderline pairs do not, lower `split.near_duplicate_max_distance`.",
            "",
            f"![near duplicates]({near_duplicate_sheet.relative_to(report_dir).as_posix()})",
            "",
        ]

    sequence = summary["sequence_similarity"]
    if sequence:
        ordered = [c for c, v in sequence.items() if v["follows_capture_order"]]
        verdict = (
            f"Neighbouring IDs are much closer for {', '.join(ordered)}: there the numbering "
            "follows the capture sequence, and grouping consecutive IDs protects against "
            "leakage."
            if ordered
            else "Neighbouring IDs are no closer than distant ones in any country: the "
            "numbering does not follow the capture sequence, so near-duplicates can only be "
            "found by image content, not by ID."
        )
        out += [
            "Mean dHash distance (bits of 64) between neighbouring image IDs and IDs half a "
            f"country apart. {verdict}",
            "",
        ]
        out += _table(
            ["country", "neighbouring IDs", "distant IDs", "capture order"],
            [
                [
                    c,
                    f"{v['neighbouring_ids']:.1f}",
                    f"{v['distant_ids']:.1f}",
                    "yes" if v["follows_capture_order"] else "no",
                ]
                for c, v in sequence.items()
            ],
        )

    resized = summary["resized"]
    out += ["## Resized images", ""]
    if resized["images"]:
        out += [
            f"{resized['images']:,} images larger than {conv_cfg['max_long_side']} px were "
            "downscaled once. Labels are normalised, so they are unchanged.",
            "",
        ]
        out += _table(
            ["country", "original -> stored", "images"],
            [[c, size, n] for c, sizes in resized["sizes"].items() for size, n in sizes.items()],
        )
    else:
        out += ["No image needed resizing.", ""]

    out += [
        "## Samples",
        "",
        "Drawn from the written YOLO images and label files, so they check the conversion "
        "end to end.",
        "",
    ]
    out += [f"![{p.stem}]({p.relative_to(report_dir).as_posix()})\n" for p in samples]
    out += [
        "## Using the dataset",
        "",
        "```bash",
        "yolo detect train data=data/processed/rdd2022_yolo/dataset.yaml model=yolo11n.pt",
        "```",
    ]
    return "\n".join(out).rstrip() + "\n"


def write_conversion_report(
    config: DataConfig,
    result: ConversionResult,
    samples: Sequence[Path],
    report_dir: Path,
    near_duplicate_sheet: Path | None = None,
) -> dict[str, Any]:
    summary = summarize(config, result)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "split_summary.json", summary)
    write_csv(
        report_dir / "excluded_images.csv",
        ("country", "stem", "reason"),
        sorted(result.selection.excluded),
    )
    markdown = render_markdown(config, summary, samples, report_dir, near_duplicate_sheet)
    write_text_lf(report_dir / "README.md", markdown)
    return summary
