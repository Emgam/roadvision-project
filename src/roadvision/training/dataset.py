"""Which dataset a run trains on: identity for MLflow, development subsets, smoke subsets."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from roadvision.data.package import SIDECAR_NAME
from roadvision.data.split import stable_key
from roadvision.training.config import SubsetSpec
from roadvision.utils.paths import write_text_lf


class DatasetError(RuntimeError):
    """The dataset to train on is missing or malformed."""


@dataclass(frozen=True)
class DatasetInfo:
    yaml_path: Path
    root: Path
    names: dict[int, str]
    images: dict[str, int]
    manifest_md5: str | None
    dvc_md5: str | None
    package: dict[str, Any] = field(default_factory=dict)

    def params(self) -> dict[str, str]:
        """Dataset identity as MLflow parameters."""
        params = {
            "dataset.name": self.root.name,
            "dataset.manifest_md5": self.manifest_md5 or "unknown",
            "dataset.dvc_md5": self.dvc_md5 or "unknown",
            "dataset.classes": ",".join(self.names[k] for k in sorted(self.names)),
        }
        params.update({f"dataset.{split}_images": str(n) for split, n in self.images.items()})
        return params

    def to_dict(self) -> dict[str, Any]:
        return {
            "yaml": str(self.yaml_path),
            "names": {str(k): v for k, v in self.names.items()},
            "images": self.images,
            "manifest_md5": self.manifest_md5,
            "dvc_md5": self.dvc_md5,
            "package": self.package,
        }


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def dvc_output_md5(project_root: Path, output: Path) -> str | None:
    """Content hash DVC recorded for `output` in ``dvc.lock`` (None if not tracked)."""
    lock = project_root / "dvc.lock"
    if not lock.is_file():
        return None
    try:
        relative = output.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return None
    stages = (yaml.safe_load(lock.read_text(encoding="utf-8")) or {}).get("stages", {})
    for stage in stages.values():
        for out in stage.get("outs", []) or []:
            if out.get("path") == relative:
                return out.get("md5")
    return None


def describe_dataset(yaml_path: Path, project_root: Path) -> DatasetInfo:
    if not yaml_path.is_file():
        raise DatasetError(
            f"dataset not found: {yaml_path}. Build it with `dvc repro` or restore it with "
            "`roadvision-data restore`."
        )
    spec = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = spec.get("names")
    if not isinstance(names, dict) or not names:
        raise DatasetError(f"{yaml_path} has no class names")
    root = yaml_path.parent

    manifest = root / "manifest.csv"
    images: dict[str, int] = {}
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as handle:
            counts = Counter(row["split"] for row in csv.DictReader(handle))
        images = {split: counts.get(split, 0) for split in ("train", "val", "test")}

    sidecar = root / SIDECAR_NAME
    package = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    return DatasetInfo(
        yaml_path=yaml_path,
        root=root,
        names={int(k): str(v) for k, v in names.items()},
        images=images,
        manifest_md5=_md5(manifest) if manifest.is_file() else None,
        dvc_md5=dvc_output_md5(project_root, root) or package.get("dvc_md5"),
        package=package,
    )


def make_subset(info: DatasetInfo, subset: SubsetSpec, seed: int, out_dir: Path) -> Path:
    """Write image lists with a seeded sample of train/val, and a dataset YAML using them.

    Nothing is copied: Ultralytics reads the image paths from the lists and finds each
    label by replacing ``/images/`` with ``/labels/``.
    """
    manifest = info.root / "manifest.csv"
    if not manifest.is_file():
        raise DatasetError(f"{manifest} not found: a subset needs the dataset manifest")
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    out_dir.mkdir(parents=True, exist_ok=True)
    lists: dict[str, str] = {}
    for split, count in (("train", subset.train), ("val", subset.val)):
        members = sorted(
            (r for r in rows if r["split"] == split), key=lambda r: stable_key(seed, r["stem"])
        )[:count]
        if not members:
            raise DatasetError(f"the dataset has no {split} images")
        path = out_dir / f"{split}.txt"
        write_text_lf(path, "".join(f"{(info.root / r['image']).as_posix()}\n" for r in members))
        lists[split] = path.as_posix()

    subset_yaml = out_dir / "subset.yaml"
    content = {**lists, "nc": len(info.names), "names": info.names}
    write_text_lf(subset_yaml, yaml.safe_dump(content, sort_keys=False))
    return subset_yaml


def make_train_subset(info: DatasetInfo, stems: set[str], out_dir: Path) -> Path:
    """Dataset YAML training on the images in `stems`, validating/testing on everything.

    The training list holds absolute paths written on THIS machine, so the committed
    selection (image IDs) works wherever the dataset lives. Validation and test point at
    the full folders of the original dataset: they are identical in every mode.
    """
    manifest = info.root / "manifest.csv"
    if not manifest.is_file():
        raise DatasetError(f"{manifest} not found: a subset needs the dataset manifest")
    with manifest.open(encoding="utf-8", newline="") as handle:
        train = [r for r in csv.DictReader(handle) if r["split"] == "train" and r["stem"] in stems]
    if len(train) != len(stems):
        outside = len(stems) - len(train)
        raise DatasetError(f"{outside} selected images are not in the training split")
    spec = yaml.safe_load(info.yaml_path.read_text(encoding="utf-8")) or {}
    base = Path(spec["path"]) if spec.get("path") else info.root
    base = base if base.is_absolute() else info.root / base

    out_dir.mkdir(parents=True, exist_ok=True)
    train_list = out_dir / "train.txt"
    lines = sorted((info.root / r["image"]).resolve().as_posix() for r in train)
    write_text_lf(train_list, "".join(f"{line}\n" for line in lines))
    content: dict[str, Any] = {"train": train_list.resolve().as_posix()}
    for split in ("val", "test"):
        if spec.get(split):
            content[split] = (base / spec[split]).resolve().as_posix()
    content |= {"nc": len(info.names), "names": info.names}
    subset_yaml = out_dir / "dataset.yaml"
    write_text_lf(subset_yaml, yaml.safe_dump(content, sort_keys=False))
    return subset_yaml


# --------------------------------------------------------------------------- image lists
@dataclass(frozen=True)
class Entry:
    """One line of an image list: the image, its label, and a stable key for seeded draws."""

    image: Path
    label: Path
    key: str


@dataclass(frozen=True)
class ListedDataset:
    yaml_path: Path
    lines: dict[str, int]  # images per list, repeats included
    whole: dict[str, int]  # untiled images per split
    tiles: dict[str, int]  # tiles per split
    sampling: dict[str, Any] | None


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise DatasetError(f"{path} not found")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect_entries(
    info: DatasetInfo,
    *,
    train_stems: set[str] | None = None,
    tiles_root: Path | None = None,
    split_of: dict[str, str] | None = None,
) -> tuple[dict[str, list[Entry]], dict[str, int], dict[str, int]]:
    """Image entries per split.

    * `train_stems`: keep only these training images (a development subset); the tiles of
      a tiled training image follow it. Validation and test are always complete.
    * `tiles_root`: images that were tiled are replaced by their tiles, in the same split.
    * `split_of`: ``stem -> split`` of an experimental protocol (default: the main split).
    """
    rows = _rows(info.root / "manifest.csv")
    tiled: set[str] = set()
    tile_rows: list[dict[str, str]] = []
    if tiles_root is not None:
        tiled = {r["stem"] for r in _rows(tiles_root / "sources.csv") if r["tiled"] == "true"}
        tile_rows = _rows(tiles_root / "manifest.csv")
    entries: dict[str, list[Entry]] = {s: [] for s in ("train", "val", "test")}
    whole = dict.fromkeys(entries, 0)
    tiles = dict.fromkeys(entries, 0)
    for row in rows:
        stem = row["stem"]
        split = split_of[stem] if split_of is not None else row["split"]
        if stem in tiled:
            continue
        if split == "train" and train_stems is not None and stem not in train_stems:
            continue
        entries[split].append(Entry(info.root / row["image"], info.root / row["label"], stem))
        whole[split] += 1
    assert tiles_root is not None or not tile_rows
    for row in tile_rows:
        split = row["split"]
        if split == "train" and train_stems is not None and row["source_stem"] not in train_stems:
            continue
        root = tiles_root
        assert root is not None
        entries[split].append(Entry(root / row["image"], root / row["label"], row["stem"]))
        tiles[split] += 1
    if train_stems is not None:
        known = {r["stem"] for r in rows if r["split"] == "train"}
        outside = len(train_stems - known)
        if outside:
            raise DatasetError(f"{outside} selected images are not in the training split")
    return entries, whole, tiles


def make_listed_dataset(
    info: DatasetInfo,
    entries: dict[str, list[Entry]],
    out_dir: Path,
    *,
    repeats: list[int] | None = None,
) -> Path:
    """Write ``train.txt``/``val.txt``/``test.txt`` (absolute paths) and a dataset YAML.

    `repeats` (aligned with ``entries["train"]``) lists an image several times: the
    training list is resampled, validation and test never are.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    content: dict[str, Any] = {}
    for split, items in entries.items():
        if not items:
            if split == "test":
                continue
            raise DatasetError(f"no {split} images to list")
        counts = repeats if split == "train" and repeats is not None else [1] * len(items)
        lines = sorted(
            entry.image.resolve().as_posix()
            for entry, n in zip(items, counts, strict=True)
            for _ in range(n)
        )
        path = out_dir / f"{split}.txt"
        write_text_lf(path, "".join(f"{line}\n" for line in lines))
        content[split] = path.resolve().as_posix()
    content |= {"nc": len(info.names), "names": info.names}
    dataset_yaml = out_dir / "dataset.yaml"
    write_text_lf(dataset_yaml, yaml.safe_dump(content, sort_keys=False))
    return dataset_yaml


def count_lines(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
