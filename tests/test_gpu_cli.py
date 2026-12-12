"""``roadvision-gpu``: the classmate's single entry point (no GPU, no dvc needed here)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from roadvision import gpu
from roadvision.data.package import package_dataset
from roadvision.utils.settings import get_settings

from .training.builders import REPO_ROOT, YoloProject, build_yolo_project

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[YoloProject]:
    project = build_yolo_project(tmp_path / "project")
    for path in (REPO_ROOT / "configs" / "train").glob("*.yaml"):
        shutil.copyfile(path, project.root / "configs" / "train" / path.name)
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(project.root))
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()
    yield project
    get_settings.cache_clear()


def finished(project: YoloProject, name: str, map5095: float) -> None:
    run_dir = project.runs / name
    run_dir.mkdir(parents=True)
    (run_dir / "roadvision_run.json").write_text(json.dumps({"status": "finished"}))
    (run_dir / "metrics.json").write_text(json.dumps({"overall": {"mAP50": 0.5, "mAP50-95": map5095}}))  # fmt: skip


def test_train_dry_run_builds_the_command(project: YoloProject, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    assert gpu.main(["train", "E1", "--device", "0", "--batch", "4", "--dry-run"]) == 0
    out = capsys.readouterr().out.strip()
    assert out.replace("\\", "/") == (
        "roadvision-train run --config configs/train/E1_yolo11n_640_rfs.yaml "
        "--device 0 --batch 4"
    )


def test_e3_follows_the_e1_e2_winner(project: YoloProject, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    assert gpu.main(["train", "E3", "--dry-run"]) == 2  # E1/E2 not finished yet
    assert gpu.main(["train", "E3", "--model", "s", "--dry-run"]) == 0
    assert "E3_yolo11s_960_rfs.yaml" in capsys.readouterr().out
    finished(project, "E1_yolo11n_640_rfs", 0.25)
    finished(project, "E2_yolo11s_640_rfs", 0.22)
    assert gpu.main(["train", "E4", "--dry-run"]) == 0
    assert "E4_yolo11n_tiles1024_rfs.yaml" in capsys.readouterr().out


def test_the_reference_baseline_is_not_retrained_by_accident(project: YoloProject) -> None:
    assert gpu.main(["train", "E0", "--dry-run"]) == 2
    assert gpu.main(["train", "E0", "--dry-run", "--allow-reference"]) == 0


def test_list_shows_every_experiment(project: YoloProject, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    finished(project, "E1_yolo11n_640_rfs", 0.25)
    assert gpu.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "E1   E1_yolo11n_640_rfs" in out and "finished" in out
    assert out.count("\n") == 12  # E0 E1 E2 A1 + two sizes of E3 E4 E5a E5b


def test_pull_restores_and_verifies_what_dvc_fetched(project: YoloProject) -> None:
    archive = project.root / "data" / "export" / "rdd2022_yolo.zip"
    calls: list[Sequence[str]] = []

    def fake_dvc(command: Sequence[str]) -> int:
        calls.append(list(command))
        package_dataset(project.dataset_root, archive, {"name": "rdd2022_yolo"})
        shutil.rmtree(project.dataset_root)  # the training machine has only the zip
        return 0

    assert gpu.main(["pull"], external=fake_dvc) == 0
    assert calls == [["dvc", "pull", "package"]]
    assert (project.dataset_root / "manifest.csv").is_file()


def test_pull_stops_when_dvc_fails(project: YoloProject) -> None:
    assert gpu.main(["pull", "--tiles"], external=lambda command: 1) == 1


def test_console_script_is_declared() -> None:
    assert 'roadvision-gpu = "roadvision.gpu:main"' in (ROOT / "pyproject.toml").read_text()


def test_pull_if_needed_fetches_only_what_is_missing(project: YoloProject) -> None:
    calls: list[Sequence[str]] = []

    def fake_dvc(command: Sequence[str]) -> int:
        calls.append(list(command))
        return 1

    assert gpu.main(["pull", "--if-needed"], external=fake_dvc) == 0  # dataset already here
    assert calls == []
    shutil.rmtree(project.dataset_root)  # a new Colab machine
    assert gpu.main(["pull", "--if-needed"], external=fake_dvc) == 1
    assert calls == [["dvc", "pull", "package"]]
