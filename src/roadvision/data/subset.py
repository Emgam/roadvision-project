"""Development subsets: a reproducible fraction of the TRAINING images (``subset`` stage).

Validation and test are never touched, so a model trained on a subset is evaluated on
exactly the same images as one trained on the full split. Nothing is copied, resized or
deleted: a subset is a list of image IDs (``<subsets_dir>/<name>/selection.csv``), turned
into an image list for Ultralytics at training time (:mod:`roadvision.training.dataset`).

Sampling (``strategy: rarest_class``), country by country:

1. Each training image with objects joins the stratum of its *rarest* class, rarity being
   that country's object count per class. An image holding a pothole and two cracks is a
   pothole image, so multi-class images protect the rare class instead of diluting it.
2. Images without objects form a ``background`` stratum.
3. Within each (country, stratum), images are ordered by a seeded SHA-256 key (identical
   on every platform) and the first ``ceil(fraction * n)`` are kept. Every non-empty
   stratum keeps at least one image, so no class disappears from any country.

Removing training images cannot create leakage: every kept image stays in the training
split, and no validation or test image is listed.

Every label of the training split is checked while reading (:mod:`roadvision.data.analysis`);
any problem stops the stage. ``selection.csv`` records, for every training image, whether it
was selected, its path in the converted dataset and its original file under ``raw_dir``.
``summary.json`` compares the full training split with the selection: images per country,
objects and images per class, multi-class images, country x class objects and box sizes at
the configured analysis sizes; ``report.md`` is the same in readable form.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roadvision.data.analysis import (
    LabelledImage,
    composition,
    read_dataset,
    size_profile,
    whole_image_scale,
)
from roadvision.data.split import stable_key
from roadvision.utils.config import DataConfig, SubsetConfig
from roadvision.utils.paths import write_text_lf

SELECTION_NAME = "selection.csv"
SUMMARY_NAME = "summary.json"
REPORT_NAME = "report.md"
BACKGROUND = "background"


class SubsetError(RuntimeError):
    """A subset cannot be built, or does not match the dataset it claims to come from."""


@dataclass(frozen=True)
class TrainImage:
    stem: str
    country: str
    counts: tuple[int, ...]  # objects per class id

    @property
    def objects(self) -> int:
        return sum(self.counts)


@dataclass(frozen=True)
class SubsetResult:
    directory: Path
    selected: int
    total: int
    summary: dict[str, Any]


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_labelled_train_images(dataset_root: Path, num_classes: int) -> list[LabelledImage]:
    """Training images with their checked labels; any label problem raises SubsetError."""
    images, problems = read_dataset(dataset_root, num_classes, ("train",))
    if problems:
        shown = "; ".join(problems[:5])
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise SubsetError(f"{len(problems)} label problems in the training split: {shown}{more}")
    if not images:
        raise SubsetError(f"{dataset_root / 'manifest.csv'} lists no training images")
    return images


def read_train_images(dataset_root: Path, num_classes: int) -> list[TrainImage]:
    """Training images of a converted dataset, with their objects per class (from labels)."""
    return [
        TrainImage(i.stem, i.country, i.counts(num_classes))
        for i in read_labelled_train_images(dataset_root, num_classes)
    ]


def original_paths(config: DataConfig, images: Sequence[LabelledImage]) -> dict[str, str]:
    """``stem -> original file relative to raw_dir`` (as ``convert`` read it).

    Derived from the layout, so the selection is identical on every machine; when the
    validated image table is present, every derived path is checked against it.
    """
    derived = {i.stem: f"{i.country}/{config.layout.images}/{Path(i.image).name}" for i in images}
    table = Path(config.interim_dir) / "images.csv"
    if table.is_file():
        with table.open(encoding="utf-8", newline="") as handle:
            recorded = {row["stem"]: row["image_file"] for row in csv.DictReader(handle)}
        wrong = [s for s, path in derived.items() if s in recorded and recorded[s] != path]
        if wrong:
            raise SubsetError(
                f"{len(wrong)} original paths differ from {table}, e.g. {wrong[0]}: "
                f"{recorded[wrong[0]]} (derived {derived[wrong[0]]})"
            )
    return derived


def strata(images: Sequence[TrainImage], num_classes: int) -> dict[str, str]:
    """``stem -> stratum``: the image's rarest class in its country, or ``background``."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0] * num_classes)
    for image in images:
        for class_id, n in enumerate(image.counts):
            totals[image.country][class_id] += n
    result = {}
    for image in images:
        present = [c for c, n in enumerate(image.counts) if n]
        if not present:
            result[image.stem] = BACKGROUND
        else:  # rarest first; a tie goes to the lower class id
            result[image.stem] = str(min(present, key=lambda c: (totals[image.country][c], c)))
    return result


def select(images: Sequence[TrainImage], num_classes: int, fraction: float, seed: int) -> set[str]:
    """Stems of the selected images (see the module docstring)."""
    stratum_of = strata(images, num_classes)
    groups: dict[tuple[str, str], list[TrainImage]] = defaultdict(list)
    for image in images:
        groups[(image.country, stratum_of[image.stem])].append(image)
    selected: set[str] = set()
    for (country, stratum), members in sorted(groups.items()):
        ordered = sorted(members, key=lambda i: stable_key(seed, f"{country}:{stratum}:{i.stem}"))
        selected.update(i.stem for i in ordered[: math.ceil(fraction * len(ordered))])
    return selected


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def summarize(
    images: Sequence[TrainImage], chosen: set[str], class_names: dict[int, str]
) -> dict[str, Any]:
    """Counts and shares per country, class and (country, class): the evidence of balance."""
    countries: dict[str, Counter[str]] = defaultdict(Counter)
    classes: dict[str, Counter[str]] = defaultdict(Counter)
    pairs: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for image in images:
        kept = image.stem in chosen
        countries[image.country]["images"] += 1
        countries[image.country]["selected"] += kept
        if not image.objects:
            countries[image.country]["background"] += 1
            countries[image.country]["selected_background"] += kept
        for class_id, n in enumerate(image.counts):
            if not n:
                continue
            name = class_names[class_id]
            for counter in (classes[name], pairs[image.country][name]):
                counter["objects"] += n
                counter["images"] += 1
                counter["selected_objects"] += n * kept
                counter["selected_images"] += kept

    def finish(counter: Counter[str], part: str, whole: str) -> dict[str, Any]:
        return {**dict(counter), "share": _share(counter[part], counter[whole])}

    pair_shares = [
        share
        for by in pairs.values()
        for c in by.values()
        if (share := _share(c["selected_objects"], c["objects"])) is not None
    ]
    return {
        "countries": {k: finish(v, "selected", "images") for k, v in sorted(countries.items())},
        "classes": {
            name: finish(classes[name], "selected_objects", "objects")
            for name in class_names.values()
            if name in classes
        },
        "country_class": {
            country: {
                name: finish(counter, "selected_objects", "objects")
                for name, counter in sorted(by.items())
            }
            for country, by in sorted(pairs.items())
        },
        "object_share_range": [min(pair_shares), max(pair_shares)] if pair_shares else None,
    }


def selection_csv(
    images: Sequence[TrainImage],
    chosen: set[str],
    stratum_of: dict[str, str],
    class_names: dict[int, str],
    paths: Mapping[str, tuple[str, str]] | None = None,
) -> str:
    """One row per training image; `paths` adds ``image`` and ``original_image`` columns."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    names = [class_names[i] for i in sorted(class_names)]
    counts = [f"n_{n}" for n in names]
    extra = ["image", "original_image"] if paths is not None else []
    writer.writerow(["stem", "country", "stratum", "objects", *counts, "selected", *extra])
    for image in sorted(images, key=lambda i: (i.country, i.stem)):
        stratum = stratum_of[image.stem]
        label = stratum if stratum == BACKGROUND else class_names[int(stratum)]
        located = list(paths[image.stem]) if paths is not None else []
        writer.writerow(
            [image.stem, image.country, label, image.objects, *image.counts,
             "true" if image.stem in chosen else "false", *located]
        )  # fmt: skip
    return buffer.getvalue()


def analysis(
    config: DataConfig, images: Sequence[LabelledImage], chosen: set[str]
) -> dict[str, Any]:
    """Full training split versus selection: composition and box sizes per analysis size."""
    small = config.validation.small_after_resize_px
    sizes = sorted({*config.validation.analysis_imgsz, 640, 960})
    result = {}
    for label, members in (
        ("full_train", list(images)),
        ("selected", [i for i in images if i.stem in chosen]),
    ):
        result[label] = {
            **composition(members, config.class_names),
            "box_size": {
                str(size): size_profile(members, whole_image_scale(size), config.class_names, small)
                for size in sizes
            },
        }
    return result


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def render_report(summary: dict[str, Any]) -> str:
    """``report.md``: the evidence that the subset keeps the dataset's balance."""
    full, sel = summary["analysis"]["full_train"], summary["analysis"]["selected"]
    lines = [
        f"# Development subset `{summary['name']}`",
        "",
        f"Generated by `roadvision-data subset` (strategy `{summary['strategy']}`, fraction "
        f"{summary['fraction']}, seed {summary['seed']}). Validation and test are not "
        "subsampled. Do not edit: re-run `dvc repro subset`.",
        "",
        f"Selected **{summary['selected_images']}** of {summary['train_images']} training "
        f"images; selection SHA-256 `{summary['selection_sha256']}`.",
        "",
        "## Images per country",
        "",
        "| Country | Train | Selected | Share | Multi-class (train) | Multi-class (selected) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for country, info in full["images_per_country"].items():
        chosen = sel["images_per_country"].get(country, {})
        lines.append(
            f"| {country} | {info['images']} | {chosen.get('images', 0)} | "
            f"{_pct(summary['countries'][country]['share'])} | "
            f"{_pct(info['multi_class_share'])} | {_pct(chosen.get('multi_class_share'))} |"
        )
    lines += [
        "",
        "## Objects and images per class",
        "",
        "| Class | Objects (train) | Objects (selected) | Share kept | Images (train) "
        "| Images (selected) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, info in full["objects_per_class"].items():
        kept = sel["objects_per_class"][name]["objects"]
        share = kept / info["objects"] if info["objects"] else None
        lines.append(
            f"| {name} | {info['objects']} | {kept} | {_pct(share)} | "
            f"{full['images_per_class'][name]} | {sel['images_per_class'][name]} |"
        )
    low, high = summary["object_share_range"] or (None, None)
    lines += [
        "",
        f"Objects kept per (country, class): {_pct(low)} to {_pct(high)}.",
        "",
        "## Box sizes as the network sees them (shorter side, px)",
        "",
        "| imgsz | Set | Boxes | p5 | p25 | p50 | Share below threshold |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for size in full["box_size"]:
        for label, part in (("train", full), ("selected", sel)):
            profile = part["box_size"][size]
            pct = profile["shorter_side_px"] or {}
            below = next(v for k, v in profile.items() if k.startswith("share_below_"))
            lines.append(
                f"| {size} | {label} | {profile['boxes']} | {pct.get('p5', 'n/a')} | "
                f"{pct.get('p25', 'n/a')} | {pct.get('p50', 'n/a')} | {_pct(below)} |"
            )
    return "\n".join(lines) + "\n"


def build_subset(config: DataConfig, name: str) -> SubsetResult:
    """Select subset `name` from the converted dataset and write its files."""
    if name not in config.subsets:
        configured = ", ".join(config.subsets) or "none"
        raise SubsetError(f"unknown subset {name!r}; configured: {configured}")
    spec: SubsetConfig = config.subsets[name]
    root = Path(config.processed_dir)
    labelled = read_labelled_train_images(root, config.num_classes)
    images = [TrainImage(i.stem, i.country, i.counts(config.num_classes)) for i in labelled]
    chosen = select(images, config.num_classes, spec.fraction, spec.seed)
    stratum_of = strata(images, config.num_classes)
    originals = original_paths(config, labelled)
    paths = {i.stem: (i.image, originals[i.stem]) for i in labelled}

    directory = Path(config.subsets_dir) / name
    selection = directory / SELECTION_NAME
    write_text_lf(selection, selection_csv(images, chosen, stratum_of, config.class_names, paths))

    with (root / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        split_counts = Counter(row["split"] for row in csv.DictReader(handle))
    summary = {
        "name": name,
        "strategy": spec.strategy,
        "fraction": spec.fraction,
        "seed": spec.seed,
        "source": {
            "dataset": root.name,
            "manifest_md5": file_md5(root / "manifest.csv"),
            "images": {s: split_counts.get(s, 0) for s in ("train", "val", "test")},
        },
        "train_images": len(images),
        "selected_images": len(chosen),
        "excluded_images": len(images) - len(chosen),
        "selection_file": SELECTION_NAME,
        "selection_sha256": file_sha256(selection),
        "note": "val and test are not subsampled: they are identical to the full dataset",
        "annotation_check": {
            "images_checked": len(labelled),
            "objects_checked": sum(len(i.boxes) for i in labelled),
            "problems": 0,
        },
        **summarize(images, chosen, config.class_names),
        "analysis": analysis(config, labelled, chosen),
    }
    write_text_lf(directory / SUMMARY_NAME, json.dumps(summary, indent=2) + "\n")
    write_text_lf(directory / REPORT_NAME, render_report(summary))
    return SubsetResult(directory, len(chosen), len(images), summary)


def subset_problems(directory: Path, dataset_root: Path) -> list[str]:
    """Why subset `directory` cannot be used with `dataset_root` (empty list: it can)."""
    summary_file, selection = directory / SUMMARY_NAME, directory / SELECTION_NAME
    if not summary_file.is_file() or not selection.is_file():
        return [f"{directory}: {SUMMARY_NAME} or {SELECTION_NAME} missing (run `dvc repro subset`)"]
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    problems = []
    if file_sha256(selection) != summary.get("selection_sha256"):
        problems.append(f"{selection} was modified: its SHA-256 differs from {SUMMARY_NAME}")
    manifest = dataset_root / "manifest.csv"
    if not manifest.is_file():
        return [*problems, f"{manifest} not found"]
    if file_md5(manifest) != summary.get("source", {}).get("manifest_md5"):
        problems.append(
            f"{directory.name} was built from another dataset version (manifest MD5 "
            f"{summary.get('source', {}).get('manifest_md5')}, this dataset {file_md5(manifest)})"
        )
    with manifest.open(encoding="utf-8", newline="") as handle:
        train = {row["stem"] for row in csv.DictReader(handle) if row["split"] == "train"}
    chosen = selected_stems(directory)
    outside = sorted(chosen - train)
    if outside:
        problems.append(
            f"{len(outside)} selected images are not training images, e.g. {outside[:3]}"
        )
    if len(chosen) != summary.get("selected_images"):
        expected = summary.get("selected_images")
        problems.append(f"{len(chosen)} images selected, {SUMMARY_NAME} says {expected}")
    return problems


def selected_stems(directory: Path) -> set[str]:
    with (directory / SELECTION_NAME).open(encoding="utf-8", newline="") as handle:
        return {row["stem"] for row in csv.DictReader(handle) if row["selected"] == "true"}


def load_subset(directory: Path, dataset_root: Path) -> tuple[set[str], dict[str, Any]]:
    """Selected stems and summary, after checking they belong to `dataset_root`."""
    problems = subset_problems(directory, dataset_root)
    if problems:
        raise SubsetError("; ".join(problems))
    summary = json.loads((directory / SUMMARY_NAME).read_text(encoding="utf-8"))
    return selected_stems(directory), summary
