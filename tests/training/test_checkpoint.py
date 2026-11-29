"""``roadvision-train checkpoint``, the run's starting commit and the recorded environment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from roadvision.training import cli
from roadvision.training import train as train_module
from roadvision.training.checkpoint import CheckpointError, publish_checkpoint
from roadvision.training.environment import environment_params, runtime_name
from roadvision.utils.settings import get_settings

from .builders import write_train_config
from .conftest import Harness


def test_a_finished_run_is_published_for_dvc(harness: Harness) -> None:
    harness.run()
    out = publish_checkpoint(harness.config, harness.settings())
    assert out == harness.project.root / "models" / "checkpoints" / "test_run"
    assert sorted(p.name for p in out.iterdir()) == [
        "best.pt", "dataset.json", "environment.json", "metrics.json", "model.json",
    ]  # fmt: skip
    best = harness.run_dir / "weights" / "best.pt"
    assert (out / "best.pt").read_bytes() == best.read_bytes()
    meta = json.loads((out / "model.json").read_text(encoding="utf-8"))
    assert meta["weights_sha256"] == hashlib.sha256(best.read_bytes()).hexdigest()
    state = harness.state()
    assert meta["mlflow_run_id"] == state["mlflow_run_id"]
    assert meta["config_sha256"] == state["config_sha256"]
    assert meta["git_commit"] == state["git_commit"]
    assert meta["config_file"] == "configs/train/test.yaml"
    assert meta["seed"] == 0 and meta["imgsz"] == 320
    assert meta["best_epoch"] == 2 and meta["stopping_reason"] == "max_epochs"
    assert meta["classes"] == {"0": "D00", "1": "D10", "2": "D20", "3": "D40"}
    assert "dvc_md5" in meta["dataset"]  # None here: the test project has no dvc.lock
    assert meta["validation"]["mAP50-95"] is not None


def test_publishing_twice_gives_identical_files(harness: Harness) -> None:
    harness.run()
    out = publish_checkpoint(harness.config, harness.settings())
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    (out / "stale.txt").write_text("left over")
    publish_checkpoint(harness.config, harness.settings())
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first, "same DVC hash"


def test_whole_image_metrics_are_included_when_evaluated(harness: Harness) -> None:
    harness.run()
    coco = harness.run_dir / "coco_val"
    coco.mkdir()
    (coco / "metrics.json").write_text(json.dumps({"mAP50": 0.5, "mAP50-95": 0.25}))
    out = publish_checkpoint(harness.config, harness.settings())
    assert (out / "coco_val.json").is_file()
    meta = json.loads((out / "model.json").read_text(encoding="utf-8"))
    assert meta["whole_image"] == {"val": {"mAP50": 0.5, "mAP50-95": 0.25}}


def test_unfinished_or_changed_runs_are_refused(harness: Harness) -> None:
    with pytest.raises(CheckpointError, match="not finished"):
        publish_checkpoint(harness.config, harness.settings())
    harness.run()
    write_train_config(harness.project, train={"epochs": 4})  # same file, other content
    with pytest.raises(CheckpointError, match="changed since"):
        publish_checkpoint(harness.config, harness.settings())


def test_cli_prints_the_dvc_commands(harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    harness.run()
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(harness.project.root))
    monkeypatch.setenv("ROADVISION_RUNS_DIR", str(harness.project.runs))
    get_settings.cache_clear()
    try:
        assert cli.main(["checkpoint", "--config", "configs/train/test.yaml"]) == 0
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert "dvc add models/checkpoints/test_run" in out
    assert "dvc push models/checkpoints/test_run.dvc" in out
    assert "git add models/checkpoints/test_run.dvc" in out


# --------------------------------------------------------------------------- commit
def test_the_starting_commit_is_kept_and_a_changed_one_is_flagged(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    commits = iter(["a" * 40, "b" * 40])
    current = {"value": next(commits)}
    monkeypatch.setattr(train_module, "code_version", lambda root: {"git_commit": current["value"], "git_dirty": "false"})  # fmt: skip
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    assert harness.state()["git_commit"] == "a" * 40
    harness.world.interrupt_at_epoch = None
    current["value"] = next(commits)
    harness.run()
    assert harness.state()["git_commit"] == "a" * 40, "the run keeps the commit it started on"
    (run,) = harness.store.runs.values()
    assert run.tags["code.git_commit_session2"] == "b" * 40


def test_old_state_files_without_a_commit_still_resume(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    state_file = harness.run_dir / "roadvision_run.json"
    state = json.loads(state_file.read_text())
    del state["git_commit"]
    state_file.write_text(json.dumps(state))
    harness.world.interrupt_at_epoch = None
    harness.run()
    assert harness.state()["status"] == "finished"


# --------------------------------------------------------------------------- environment
@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"COLAB_RELEASE_TAG": "release-colab_20261120"}, "colab"),
        ({"COLAB_GPU": "1"}, "colab"),
        ({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "kaggle"),
        ({"PATH": "/usr/bin"}, "local"),
    ],
)
def test_runtime_is_recognised(environ: dict[str, str], expected: str) -> None:
    assert runtime_name(environ) == expected


def test_dvc_version_and_runtime_are_logged() -> None:
    env = {
        "python": "3.12.3", "device": "Tesla T4", "platform": "Linux", "runtime": "colab",
        "packages": {"torch": "2.8.0", "ultralytics": "8.4.213", "albumentations": "2.0.8",
                     "mlflow": "3.18.0", "dvc": "3.63.0"},
    }  # fmt: skip
    params = environment_params({"git_commit": "c" * 40, "git_dirty": "false"}, env)
    assert params["env.runtime"] == "colab"
    assert params["env.dvc"] == "3.63.0"
    assert params["code.git_commit"] == "c" * 40


def test_runs_record_where_they_ran(harness: Harness, tmp_path: Path) -> None:
    harness.run()
    environment = json.loads((harness.run_dir / "environment.json").read_text())
    assert environment["runtime"] in {"colab", "kaggle", "local"}
    assert "dvc" in environment["packages"]
