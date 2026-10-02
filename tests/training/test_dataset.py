from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from roadvision.data.package import SIDECAR_NAME
from roadvision.training.config import SubsetSpec
from roadvision.training.dataset import (
    DatasetError,
    describe_dataset,
    dvc_output_md5,
    make_subset,
)

from .builders import YoloProject


def write_lock(project: YoloProject, md5: str) -> None:
    lock = {
        "schema": "2.0",
        "stages": {
            "convert": {
                "outs": [
                    {"path": "reports/dataset", "md5": "r.dir"},
                    {"path": "data/processed/rdd2022_yolo", "md5": md5},
                ]
            }
        },
    }
    (project.root / "dvc.lock").write_text(yaml.safe_dump(lock), encoding="utf-8")


def test_dataset_identity(project: YoloProject) -> None:
    write_lock(project, "abc.dir")
    info = describe_dataset(project.dataset_yaml, project.root)

    assert info.names == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
    assert info.images == {"train": 12, "val": 6, "test": 4}
    assert info.dvc_md5 == "abc.dir"
    assert len(info.manifest_md5 or "") == 32
    assert info.params() == {
        "dataset.name": "rdd2022_yolo",
        "dataset.manifest_md5": info.manifest_md5,
        "dataset.dvc_md5": "abc.dir",
        "dataset.classes": "D00,D10,D20,D40",
        "dataset.train_images": "12",
        "dataset.val_images": "6",
        "dataset.test_images": "4",
    }
    assert json.loads(json.dumps(info.to_dict()))["names"]["3"] == "D40"


def test_manifest_hash_changes_with_the_split(project: YoloProject) -> None:
    before = describe_dataset(project.dataset_yaml, project.root).manifest_md5
    manifest = project.dataset_root / "manifest.csv"
    manifest.write_text(manifest.read_text().replace("val,", "test,", 1), encoding="utf-8")
    assert describe_dataset(project.dataset_yaml, project.root).manifest_md5 != before


def test_restored_dataset_takes_its_dvc_hash_from_the_package(project: YoloProject) -> None:
    """On Colab there is no dvc.lock; the zip carries the identity recorded on your PC."""
    sidecar = {"name": "rdd2022_yolo", "dvc_md5": "from-pc.dir", "manifest_md5": "m"}
    (project.dataset_root / SIDECAR_NAME).write_text(json.dumps(sidecar), encoding="utf-8")
    info = describe_dataset(project.dataset_yaml, project.root)
    assert info.dvc_md5 == "from-pc.dir"
    assert info.package == sidecar


def test_unknown_dataset_identity_is_explicit(project: YoloProject) -> None:
    (project.dataset_root / "manifest.csv").unlink()
    info = describe_dataset(project.dataset_yaml, project.root)
    assert info.params()["dataset.manifest_md5"] == "unknown"
    assert info.params()["dataset.dvc_md5"] == "unknown"
    assert info.images == {}


def test_dvc_hash_lookup(project: YoloProject, tmp_path: Path) -> None:
    assert dvc_output_md5(project.root, project.dataset_root) is None  # no dvc.lock
    write_lock(project, "x.dir")
    assert dvc_output_md5(project.root, project.dataset_root) == "x.dir"
    assert dvc_output_md5(project.root, project.root / "data" / "other") is None
    assert dvc_output_md5(project.root, tmp_path / "outside") is None


def test_missing_or_broken_dataset(project: YoloProject) -> None:
    with pytest.raises(DatasetError, match="dvc repro"):
        describe_dataset(project.root / "nope" / "dataset.yaml", project.root)
    project.dataset_yaml.write_text("train: images/train\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="class names"):
        describe_dataset(project.dataset_yaml, project.root)


def test_subset_is_a_seeded_sample_of_existing_images(project: YoloProject, tmp_path: Path) -> None:
    info = describe_dataset(project.dataset_yaml, project.root)
    subset_yaml = make_subset(info, SubsetSpec(train=5, val=2), seed=0, out_dir=tmp_path / "s")

    spec = yaml.safe_load(subset_yaml.read_text(encoding="utf-8"))
    assert spec["nc"] == 4
    assert spec["names"] == info.names
    assert set(spec) == {"train", "val", "nc", "names"}  # never the test split
    for split, count in (("train", 5), ("val", 2)):
        lines = Path(spec[split]).read_text(encoding="utf-8").splitlines()
        assert len(lines) == count
        for line in lines:
            image = Path(line)
            assert image.is_absolute() and image.is_file()
            assert f"/images/{split}/" in line
            label = Path(line.replace("/images/", "/labels/")).with_suffix(".txt")
            assert label.is_file()  # where Ultralytics will look for it
    assert b"\r\n" not in Path(spec["train"]).read_bytes()


def test_subset_depends_only_on_the_seed(project: YoloProject, tmp_path: Path) -> None:
    info = describe_dataset(project.dataset_yaml, project.root)

    def lists(seed: int, out: str) -> str:
        spec = yaml.safe_load(make_subset(info, SubsetSpec(train=4, val=2), seed, tmp_path / out).read_text())  # fmt: skip
        return Path(spec["train"]).read_text()

    assert lists(0, "a") == lists(0, "b")
    assert lists(0, "a") != lists(1, "c")


def test_subset_larger_than_the_split_uses_all_of_it(project: YoloProject, tmp_path: Path) -> None:
    info = describe_dataset(project.dataset_yaml, project.root)
    spec = yaml.safe_load(make_subset(info, SubsetSpec(train=100, val=100), 0, tmp_path).read_text())  # fmt: skip
    assert len(Path(spec["val"]).read_text().splitlines()) == 6


def test_subset_needs_the_manifest(project: YoloProject, tmp_path: Path) -> None:
    info = describe_dataset(project.dataset_yaml, project.root)
    (project.dataset_root / "manifest.csv").unlink()
    with pytest.raises(DatasetError, match="manifest"):
        make_subset(info, SubsetSpec(train=1, val=1), 0, tmp_path)
