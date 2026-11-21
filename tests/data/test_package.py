"""Moving the finished dataset to another machine: package -> copy -> verify -> restore."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from roadvision.data import cli
from roadvision.data.package import (
    SIDECAR_NAME,
    PackageError,
    checksums_path,
    file_md5,
    package_dataset,
    restore_dataset,
    sidecar_path,
)
from roadvision.training.dataset import describe_dataset
from roadvision.utils.settings import get_settings

from ..training.builders import YoloProject, build_yolo_project

IDENTITY = {"name": "rdd2022_yolo", "dvc_md5": "abc.dir", "manifest_md5": "m"}


@pytest.fixture
def project(tmp_path: Path) -> YoloProject:
    return build_yolo_project(tmp_path / "project", counts={"train": 3, "val": 2, "test": 1})


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_package_and_restore_round_trip(project: YoloProject, tmp_path: Path) -> None:
    (project.dataset_root / "labels" / "train.cache").write_bytes(b"ultralytics cache")
    archive = tmp_path / "export" / "rdd2022_yolo.zip"

    info = package_dataset(project.dataset_root, archive, IDENTITY)

    assert info.md5 == file_md5(archive)
    assert info.size_bytes == archive.stat().st_size
    record = json.loads(sidecar_path(archive).read_text(encoding="utf-8"))
    assert record.pop("checksums") == {
        "file": "rdd2022_yolo.files.md5",
        "md5": file_md5(checksums_path(archive)),
        "files": info.files,
    }
    assert record == {
        "archive": "rdd2022_yolo.zip",
        "size_bytes": info.size_bytes,
        "md5": info.md5,
        "dataset": IDENTITY,
    }
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert all(n.startswith("rdd2022_yolo/") for n in names)
        assert not any(n.endswith(".cache") for n in names)
        assert {i.compress_type for i in zf.infolist()} == {zipfile.ZIP_STORED}
    assert info.files == len(names)

    restored = restore_dataset(archive, tmp_path / "colab" / "processed")

    assert restored == tmp_path / "colab" / "processed" / "rdd2022_yolo"
    original = tree(project.dataset_root)
    del original["labels/train.cache"]
    copy = tree(restored)
    assert json.loads(copy.pop(SIDECAR_NAME)) == IDENTITY
    assert copy == original
    assert [p.name for p in restored.parent.iterdir()] == ["rdd2022_yolo"]  # no staging left


def test_packaging_is_deterministic(project: YoloProject, tmp_path: Path) -> None:
    first = package_dataset(project.dataset_root, tmp_path / "a.zip", IDENTITY)
    second = package_dataset(project.dataset_root, tmp_path / "b.zip", IDENTITY)
    assert first.md5 == second.md5
    assert not (tmp_path / "a.zip.part").exists()


def test_corrupt_or_wrong_archive_is_refused(project: YoloProject, tmp_path: Path) -> None:
    archive = tmp_path / "d.zip"
    package_dataset(project.dataset_root, archive, IDENTITY)
    data = bytearray(archive.read_bytes())
    data[len(data) // 2] ^= 0xFF
    archive.write_bytes(bytes(data))

    with pytest.raises(PackageError, match="corrupt or incomplete"):
        restore_dataset(archive, tmp_path / "out")
    assert not (tmp_path / "out" / "rdd2022_yolo").exists()
    with pytest.raises(PackageError, match="expected 0000"):
        restore_dataset(archive, tmp_path / "out", expected_md5="0000")
    with pytest.raises(PackageError, match="not found"):
        restore_dataset(tmp_path / "missing.zip", tmp_path / "out")


def test_restore_without_record_skips_the_check(project: YoloProject, tmp_path: Path) -> None:
    archive = tmp_path / "d.zip"
    package_dataset(project.dataset_root, archive, IDENTITY)
    sidecar_path(archive).unlink()
    assert (restore_dataset(archive, tmp_path / "out") / "dataset.yaml").is_file()


def test_restore_replaces_an_existing_copy(project: YoloProject, tmp_path: Path) -> None:
    archive = tmp_path / "d.zip"
    package_dataset(project.dataset_root, archive, IDENTITY)
    stale = tmp_path / "out" / "rdd2022_yolo" / "images" / "train" / "stale.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")

    restore_dataset(archive, tmp_path / "out")
    assert not stale.exists()


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({"a/readme.txt": "x", "b/dataset.yaml": "x"}, "not a RoadVision dataset"),
        ({"a/readme.txt": "x"}, "not a RoadVision dataset"),
        ({"a/dataset.yaml": "x", "a/../../evil.txt": "x"}, "unsafe path"),
    ],
)
def test_foreign_archives_are_refused(tmp_path: Path, entries: dict[str, str], message: str) -> None:  # fmt: skip
    archive = tmp_path / "foreign.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    with pytest.raises(PackageError, match=message):
        restore_dataset(archive, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_package_needs_a_dataset(tmp_path: Path) -> None:
    with pytest.raises(PackageError, match=r"dataset\.yaml"):
        package_dataset(tmp_path, tmp_path / "x.zip", IDENTITY)


def test_package_and_restore_commands(project: YoloProject, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(project.root))
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()
    before = describe_dataset(project.dataset_yaml, project.root)

    assert cli.main(["package"]) == 0
    archive = project.root / "data" / "export" / "rdd2022_yolo.zip"
    assert archive.is_file() and sidecar_path(archive).is_file()

    destination = tmp_path / "elsewhere"
    assert cli.main(["restore", "--archive", str(archive), "--dest", str(destination)]) == 0
    after = describe_dataset(destination / "rdd2022_yolo" / "dataset.yaml", project.root)
    assert after.manifest_md5 == before.manifest_md5
    assert after.images == before.images
    assert after.package["images"] == before.images

    assert cli.main(["restore", "--archive", str(archive), "--md5", "bad"]) == 2
    assert cli.main(["restore", "--archive", str(tmp_path / "none.zip")]) == 2
