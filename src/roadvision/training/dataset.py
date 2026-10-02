"""Which dataset a run trains on: identity for MLflow, and seeded subsets for smoke tests."""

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
