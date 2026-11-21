"""Experimental alternative splits, e.g. 60/20/20 (``protocols`` stage, ``data/splits``).

The main 80/10/10 split (``convert`` stage) is the project's reference and is never changed:
its folders, manifest and every result computed on it stay valid. A *protocol* is a second,
independent assignment of the same images to train/val/test, for comparisons a supervisor
may require. It is built from the **same leakage groups** as the main split (the manifest's
``group`` column: identical images and near-duplicates), with the same balancing algorithm
(:func:`roadvision.data.split.assign_splits`: images per country, objects per class), so no
group ever spans two splits.

Nothing is copied: ``<protocols_dir>/<name>/assignment.csv`` lists every image with its
protocol split and its main split; training turns it into image lists
(:func:`roadvision.training.dataset.make_protocol_dataset`). Every run on a protocol logs
``dataset.split_id = protocol_<name>_seed<seed>``: its metrics are never comparable with
runs on the main split (``main_80_10_10_seed42``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roadvision.data.analysis import LabelledImage, read_dataset
from roadvision.data.split import SPLITS, SplitItem, assign_splits
from roadvision.utils.config import DataConfig
from roadvision.utils.paths import write_text_lf

ASSIGNMENT_NAME = "assignment.csv"
SUMMARY_NAME = "summary.json"


class ProtocolError(RuntimeError):
    """A protocol cannot be built, or does not match the dataset it claims to come from."""


@dataclass(frozen=True)
class ProtocolResult:
    directory: Path
    summary: dict[str, Any]


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign(config: DataConfig, name: str, images: list[LabelledImage]) -> list[str]:
    """Protocol split of every image (same order as `images`)."""
    spec = config.protocols[name]
    items = [
        SplitItem(i.country, i.stem, "", "0" * 16, i.counts(config.num_classes)) for i in images
    ]
    groups = [i.group for i in images]
    return assign_splits(
        items, groups, spec.ratios, spec.seed, config.country_names, config.num_classes
    )


def leakage(images: list[LabelledImage], split_of: list[str]) -> dict[str, int]:
    splits_of_group: dict[str, set[str]] = defaultdict(set)
    for image, split in zip(images, split_of, strict=True):
        splits_of_group[image.group].add(split)
    return {"groups_spanning_splits": sum(len(s) > 1 for s in splits_of_group.values())}


def build_protocol(config: DataConfig, name: str) -> ProtocolResult:
    if name not in config.protocols:
        configured = ", ".join(config.protocols) or "none"
        raise ProtocolError(f"unknown protocol {name!r}; configured: {configured}")
    root = Path(config.processed_dir)
    images, problems = read_dataset(root, config.num_classes)
    if problems:
        raise ProtocolError(f"{len(problems)} label problems, e.g. {problems[0]}")
    if not images:
        raise ProtocolError(f"{root / 'manifest.csv'} lists no images")
    split_of = assign(config, name, images)
    audit = leakage(images, split_of)
    if audit["groups_spanning_splits"]:  # cannot happen: assignment is per group
        raise ProtocolError(f"leakage invariant violated: {audit}")

    directory = Path(config.protocols_dir) / name
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["stem", "country", "group", "split", "main_split", "image"])
    for image, split in sorted(zip(images, split_of, strict=True), key=lambda p: p[0].stem):
        writer.writerow([image.stem, image.country, image.group, split, image.split, image.image])
    assignment = directory / ASSIGNMENT_NAME
    write_text_lf(assignment, buffer.getvalue())

    names = config.class_names
    per_split: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    countries: dict[str, Counter[str]] = defaultdict(Counter)
    classes: dict[str, Counter[str]] = defaultdict(Counter)
    moved: Counter[str] = Counter()
    for image, split in zip(images, split_of, strict=True):
        per_split[split]["images"] += 1
        per_split[split]["objects"] += len(image.boxes)
        per_split[split]["background_images"] += not image.boxes
        countries[image.country][split] += 1
        for box in image.boxes:
            classes[names[box.class_id]][split] += 1
        moved[f"{image.split}->{split}"] += 1
    total = len(images)
    spec = config.protocols[name]
    summary = {
        "name": name,
        "split_id": config.protocol_split_id(name),
        "experimental": True,
        "note": "never compare metrics on this protocol with runs on the main split "
        f"({config.split_id})",
        "ratios": spec.ratios,
        "seed": spec.seed,
        "source": {"dataset": root.name, "manifest_md5": _md5(root / "manifest.csv")},
        "assignment_file": ASSIGNMENT_NAME,
        "assignment_sha256": _sha256(assignment),
        "splits": {
            s: {**dict(c), "image_share": round(c["images"] / total, 4)}
            for s, c in per_split.items()
        },
        "images_by_country": {c: {s: v[s] for s in SPLITS} for c, v in sorted(countries.items())},
        "objects_by_class": {n: {s: classes[n][s] for s in SPLITS} for n in names.values()},
        "from_main_split": dict(sorted(moved.items())),
        "leakage_audit": audit,
        "groups": len({i.group for i in images}),
    }
    write_text_lf(directory / SUMMARY_NAME, json.dumps(summary, indent=2) + "\n")
    return ProtocolResult(directory, summary)


def protocol_problems(directory: Path, dataset_root: Path) -> list[str]:
    """Why protocol `directory` cannot be used with `dataset_root` (empty list: it can)."""
    summary_file, assignment = directory / SUMMARY_NAME, directory / ASSIGNMENT_NAME
    if not summary_file.is_file() or not assignment.is_file():
        return [f"{directory}: {SUMMARY_NAME} or {ASSIGNMENT_NAME} missing (dvc repro protocols)"]
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    problems = []
    if _sha256(assignment) != summary.get("assignment_sha256"):
        problems.append(f"{assignment} was modified: its SHA-256 differs from {SUMMARY_NAME}")
    manifest = dataset_root / "manifest.csv"
    if not manifest.is_file():
        return [*problems, f"{manifest} not found"]
    if _md5(manifest) != summary.get("source", {}).get("manifest_md5"):
        problems.append(f"{directory.name} was built from another dataset version")
    rows = load_assignment(directory)
    splits_of_group: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        splits_of_group[row["group"]].add(row["split"])
    if any(len(s) > 1 for s in splits_of_group.values()):
        problems.append(f"{assignment}: a leakage group spans two splits")
    return problems


def load_assignment(directory: Path) -> list[dict[str, str]]:
    with (directory / ASSIGNMENT_NAME).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
