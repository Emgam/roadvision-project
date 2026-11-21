"""`roadvision-data verify`: an unmodified copy passes anywhere; every kind of change is caught."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest
import yaml

from roadvision.data import cli
from roadvision.data.package import (
    SIDECAR_NAME,
    checksums_path,
    file_md5,
    package_dataset,
    read_checksums,
    restore_dataset,
    sidecar_path,
)
from roadvision.data.verify import quick_problems, render, verify_dataset
from roadvision.training.dataset import describe_dataset
from roadvision.utils.settings import get_settings

from ..training.builders import YoloProject, build_yolo_project


@pytest.fixture
def project(tmp_path: Path) -> YoloProject:
    return build_yolo_project(tmp_path / "project")


def package(project: YoloProject) -> Path:
    info = describe_dataset(project.dataset_yaml, project.root)
    identity = {"name": "rdd2022_yolo", "manifest_md5": info.manifest_md5,
                "dvc_md5": info.dvc_md5, "images": info.images}  # fmt: skip
    archive = project.root / "data" / "export" / "rdd2022_yolo.zip"
    package_dataset(project.dataset_root, archive, identity)
    return archive


def failed(checks: list) -> dict[str, str]:
    return {c.name: c.detail for c in checks if c.status == "fail"}


def test_package_lists_every_file_with_its_md5(project: YoloProject) -> None:
    archive = package(project)
    listing = read_checksums(checksums_path(archive))
    files = {
        p.relative_to(project.dataset_root).as_posix()
        for p in project.dataset_root.rglob("*")
        if p.is_file()
    }
    assert set(listing) == files | {SIDECAR_NAME}
    image = next(k for k in listing if k.startswith("images/train/"))
    assert listing[image] == file_md5(project.dataset_root / image)


def test_a_restored_copy_verifies_in_another_folder(project: YoloProject, tmp_path: Path) -> None:
    archive = package(project)
    restored = restore_dataset(
        archive, tmp_path / "elsewhere" / "processed"
    )  # other path, other root
    checks = verify_dataset(restored, project.root, archive=archive)
    assert not failed(checks), render(checks)
    assert {c.name: c.status for c in checks}["files"] == "ok"
    assert {c.name: c.status for c in checks}["archive"] == "ok"
    assert "VERIFIED" in render(checks)


def test_the_converted_folder_itself_verifies(project: YoloProject) -> None:
    archive = package(project)  # the converted folder has no roadvision_dataset.json: optional
    assert not failed(verify_dataset(project.dataset_root, project.root, archive=archive))


def test_a_modified_image_is_caught_by_the_full_check_only(project: YoloProject) -> None:
    archive = package(project)
    image = next((project.dataset_root / "images" / "val").glob("*.jpg"))
    image.write_bytes(image.read_bytes() + b"x")
    assert (
        "modified"
        in failed(verify_dataset(project.dataset_root, project.root, archive=archive))["files"]
    )
    assert not failed(
        verify_dataset(project.dataset_root, project.root, archive=archive, quick=True)
    )


def test_added_files_are_caught_but_label_caches_are_ignored(project: YoloProject) -> None:
    archive = package(project)
    (project.dataset_root / "labels" / "train.cache").write_bytes(b"ultralytics cache")
    assert not failed(verify_dataset(project.dataset_root, project.root, archive=archive))
    (project.dataset_root / "images" / "train" / "intruder.jpg").write_bytes(b"x")
    assert (
        "unexpected"
        in failed(verify_dataset(project.dataset_root, project.root, archive=archive))["files"]
    )


def test_a_missing_label_is_caught(project: YoloProject) -> None:
    archive = package(project)
    next((project.dataset_root / "labels" / "test").glob("*.txt")).unlink()
    problems = failed(verify_dataset(project.dataset_root, project.root, archive=archive))
    assert "missing" in problems["files"]
    assert "listed files missing" in problems["splits and leakage"]


def test_a_changed_manifest_is_caught(project: YoloProject) -> None:
    archive = package(project)
    manifest = project.dataset_root / "manifest.csv"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace("\nval,", "\ntrain,", 1), encoding="utf-8"
    )
    problems = failed(
        verify_dataset(project.dataset_root, project.root, archive=archive, quick=True)
    )
    assert "approved" in problems["manifest"]


def test_a_group_spanning_two_splits_is_reported_as_leakage(project: YoloProject) -> None:
    manifest = project.dataset_root / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    val = next(r for r in rows if r["split"] == "val")
    val["group"] = next(r for r in rows if r["split"] == "train")["group"]  # a near-duplicate pair
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    problems = failed(verify_dataset(project.dataset_root, project.root, quick=True))
    assert "span two splits" in problems["splits and leakage"]


def test_a_corrupt_archive_and_a_dvc_lock_mismatch_are_caught(project: YoloProject) -> None:
    archive = package(project)
    good_md5 = file_md5(archive)
    lock = {"schema": "2.0", "stages": {"package": {"outs": [
        {"path": "data/export/rdd2022_yolo.zip", "md5": good_md5},
        {"path": "data/export/rdd2022_yolo.zip.json", "md5": file_md5(sidecar_path(archive))},
    ]}}}  # fmt: skip
    (project.root / "dvc.lock").write_text(yaml.safe_dump(lock), encoding="utf-8")
    checks = {
        c.name: c for c in verify_dataset(project.dataset_root, project.root, archive=archive)
    }
    assert checks["archive"].status == "ok" and "dvc.lock" in checks["archive"].detail
    assert checks["sidecar vs dvc.lock"].status == "ok"

    lock["stages"]["package"]["outs"][0]["md5"] = "0" * 32  # Git now approves another zip
    (project.root / "dvc.lock").write_text(yaml.safe_dump(lock), encoding="utf-8")
    assert (
        "dvc.lock"
        in failed(verify_dataset(project.dataset_root, project.root, archive=archive))["archive"]
    )

    with archive.open("ab") as handle:  # truncated or corrupted copy
        handle.write(b"\0")
    assert (
        "sidecar"
        in failed(verify_dataset(project.dataset_root, project.root, archive=archive))["archive"]
    )


def test_a_missing_dataset_says_how_to_get_it(tmp_path: Path) -> None:
    (check,) = verify_dataset(tmp_path / "nothing", tmp_path)
    assert check.status == "fail" and "dvc pull package" in check.detail


def test_quick_problems_is_empty_for_an_unmodified_dataset(project: YoloProject) -> None:
    archive = package(project)
    assert quick_problems(project.dataset_root, project.root, archive, {}) == []
    shutil.copyfile(project.dataset_root / "manifest.csv", project.root / "backup.csv")
    (project.dataset_root / "manifest.csv").write_text(
        "split,country,stem,image,label,group\n", encoding="utf-8"
    )
    assert quick_problems(project.dataset_root, project.root, archive, {})


def test_cli_exit_codes(project: YoloProject, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    package(project)
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(project.root))
    get_settings.cache_clear()
    try:
        assert cli.main(["verify"]) == 0  # dev50 not built yet: reported, not a failure
        assert "not built yet" in capsys.readouterr().out
        assert cli.main(["subset"]) == 0
        assert cli.main(["verify"]) == 0
        output = capsys.readouterr().out
        assert "dataset VERIFIED" in output and "[ OK ] subset dev50" in output
        next((project.dataset_root / "images" / "train").glob("*.jpg")).write_bytes(b"changed")
        assert cli.main(["verify", "--quick"]) == 0  # quick does not hash images
        assert cli.main(["verify"]) == 2
        assert "NOT VERIFIED" in capsys.readouterr().out
    finally:
        get_settings.cache_clear()
