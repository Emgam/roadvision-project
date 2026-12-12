"""Development experiments: subset training, dataset guards, GPU guard, compare and export.

Ultralytics and MLflow are the fakes of `fakes.py`; nothing here needs a GPU.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import zipfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from roadvision.data.subset import SELECTION_NAME, SUMMARY_NAME, build_subset
from roadvision.training import cli
from roadvision.training.callbacks import EpochLogger
from roadvision.training.config import load_train_config
from roadvision.training.train import TrainingError, TrainOptions, run_training
from roadvision.utils.config import load_data_config
from roadvision.utils.settings import get_settings

from .builders import REPO_ROOT, write_train_config
from .conftest import Harness
from .fakes import FakeTracker, json_resumable


def build_dev50(harness: Harness) -> Path:
    return build_subset(load_data_config(settings=harness.settings()), "dev50").directory


def dev_harness(harness: Harness) -> Harness:
    build_dev50(harness)
    harness.config = write_train_config(harness.project, data={"train_subset": "dev50"})
    return harness


def only_run(harness: Harness) -> Any:
    (run,) = harness.store.runs.values()
    return run


# --------------------------------------------------------------------------- configs
def _config(name: str) -> Any:
    return load_train_config(REPO_ROOT / "configs" / "train" / f"{name}.yaml", REPO_ROOT)


def test_e_series_isolates_one_factor_per_step() -> None:
    e1, e2 = _config("E1_yolo11n_640_rfs"), _config("E2_yolo11s_640_rfs")
    assert (e1.model.weights, e2.model.weights) == ("yolo11n.pt", "yolo11s.pt")
    same = {"imgsz", "batch"}
    assert e1.train.model_dump(exclude=same) == e2.train.model_dump(exclude=same)
    assert e1.data == e2.data and e1.augmentation == e2.augmentation
    for size in ("n", "s"):
        e3 = _config(f"E3_yolo11{size}_960_rfs")
        e4 = _config(f"E4_yolo11{size}_tiles1024_rfs")
        e5a = _config(f"E5a_yolo11{size}_640_clspw")
        e5b = _config(f"E5b_yolo11{size}_640_unweighted")
        base = e1 if size == "n" else e2
        assert e3.train.imgsz == 960 and e3.data == base.data
        assert e4.train.imgsz == 1024 and e4.data.tiles is not None
        assert e4.data.model_dump(exclude={"tiles"}) == base.data.model_dump(exclude={"tiles"})
        assert e5a.balancing == "cls_pw=0.5" and e5a.data.sampling.strategy == "none"
        assert e5b.balancing == "none"
        for config in (e3, e4, e5a, e5b):
            assert config.model.weights == base.model.weights
            assert config.augmentation == base.augmentation
    aug = _config("A1_yolo11n_640_default_aug")
    assert aug.data == e1.data and aug.train == e1.train and aug.augmentation != e1.augmentation


def test_every_e_experiment_follows_the_training_rules() -> None:
    names = sorted(p.stem for p in (REPO_ROOT / "configs" / "train").glob("[EA][0-9]*.yaml"))
    assert len(names) == 11
    for name in names:
        config = _config(name)
        assert config.experiment.name == name, "the run folder is the file name"
        assert config.data.train_subset == "dev50" and config.data.mode == "development:dev50"
        assert config.train.epochs <= 100 and 20 <= config.train.patience <= 30
        assert config.train.seed == 0 and config.train.deterministic
        assert config.model.weights.endswith(".pt"), "pretrained weights"
        assert config.train.optimizer == "SGD"
        batch_limit = {640: 8, 960: 4, 1024: 4}[config.train.imgsz]
        assert config.train.batch <= batch_limit, "fits a 4 GB GPU without AMP"


def test_road_damage_augmentation_profile_has_the_requested_values() -> None:
    augmentation = _config("E1_yolo11n_640_rfs").augmentation.model_dump()
    assert augmentation == {
        "hsv_h": 0.015, "hsv_s": 0.5, "hsv_v": 0.3, "degrees": 5.0, "translate": 0.1,
        "scale": 0.3, "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "fliplr": 0.5,
        "mosaic": 0.5, "mixup": 0.0, "copy_paste": 0.0, "albumentations": "default",
    }  # fmt: skip
    assert _config("E1_yolo11n_640_rfs").train.close_mosaic == 10


def test_the_baseline_experiment_is_unchanged() -> None:
    baseline = _config("yolo11n_baseline")
    assert baseline.experiment.name == "A_yolo11n_baseline"
    assert baseline.data.mode == "full" and baseline.balancing == "none"
    assert (baseline.train.epochs, baseline.train.patience, baseline.train.batch) == (100, 30, 16)
    assert (baseline.augmentation.mosaic, baseline.augmentation.hsv_s) == (1.0, 0.7)
    sha = "3e064198"  # SHA-256 prefix of the original file: the E0 reference
    from roadvision.training.config import config_sha256

    assert config_sha256(REPO_ROOT / "configs/train/yolo11n_baseline.yaml").startswith(sha)


def test_smoke_subset_and_train_subset_are_exclusive(harness: Harness) -> None:
    path = write_train_config(harness.project, "both.yaml", data={"subset": {"train": 4, "val": 2}, "train_subset": "dev50"})  # fmt: skip
    with pytest.raises(Exception, match="not both"):
        load_train_config(path, harness.project.root)


# --------------------------------------------------------------------------- subset training
def test_subset_training_lists_only_selected_training_images(harness: Harness) -> None:
    harness = dev_harness(harness)
    harness.run()

    data_yaml = Path(harness.world.train_calls[0]["data"])
    spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    listed = Path(spec["train"]).read_text(encoding="utf-8").splitlines()
    summary = json.loads((harness.project.root / "data/subsets/dev50" / SUMMARY_NAME).read_text())
    assert len(listed) == summary["selected_images"] < 12
    assert all(Path(p).is_absolute() and "/images/train/" in p for p in listed)
    # validation and test are the complete folders of the original dataset
    assert Path(spec["val"]) == (harness.project.dataset_root / "images" / "val").resolve()
    assert Path(spec["test"]) == (harness.project.dataset_root / "images" / "test").resolve()
    assert harness.world.val_calls[0]["data"] == str(data_yaml)


def test_subset_identity_is_logged_with_the_run(harness: Harness) -> None:
    harness = dev_harness(harness)
    harness.run()

    run = only_run(harness)
    summary = json.loads((harness.project.root / "data/subsets/dev50" / SUMMARY_NAME).read_text())
    assert run.params["dataset.mode"] == "development:dev50"
    assert run.params["data.train_subset"] == "dev50"
    assert run.params["dataset.subset_selection_sha256"] == summary["selection_sha256"]
    assert run.params["dataset.subset_train_images"] == str(summary["selected_images"])
    assert run.tags["dataset_mode"] == "development:dev50"
    assert {"setup/subset/summary.json", "setup/subset/selection.csv"} <= set(run.artifacts)
    recorded = json.loads((harness.run_dir / "dataset.json").read_text(encoding="utf-8"))
    assert recorded["mode"] == "development:dev50"
    assert recorded["train_subset"]["selection_sha256"] == summary["selection_sha256"]


def test_full_mode_is_recorded_too(harness: Harness) -> None:
    harness.run()
    run = only_run(harness)
    assert run.params["dataset.mode"] == "full" and run.params["data.train_subset"] == "None"


def test_a_modified_subset_blocks_training(harness: Harness) -> None:
    harness = dev_harness(harness)
    selection = harness.project.root / "data/subsets/dev50" / SELECTION_NAME
    selection.write_text(
        selection.read_text(encoding="utf-8").replace("false", "true", 1), encoding="utf-8"
    )
    with pytest.raises(TrainingError, match="was modified"):
        harness.run()
    assert harness.world.train_calls == []


def test_an_undefined_subset_is_refused(harness: Harness) -> None:
    harness.config = write_train_config(harness.project, data={"train_subset": "dev10"})
    with pytest.raises(TrainingError, match="not defined"):
        harness.run()


# --------------------------------------------------------------------------- dataset guards
def test_a_dataset_that_is_not_the_approved_version_blocks_training(harness: Harness) -> None:
    sidecar = harness.project.root / "data" / "export" / "rdd2022_yolo.zip.json"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(
        json.dumps({"md5": "x", "dataset": {"manifest_md5": "0" * 32, "images": {}}})
    )
    with pytest.raises(TrainingError, match="not the approved version"):
        harness.run()
    assert harness.world.train_calls == []


def test_a_run_is_never_resumed_on_another_dataset(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    recorded = json.loads((harness.run_dir / "dataset.json").read_text(encoding="utf-8"))
    recorded["manifest_md5"] = "f" * 32  # the run started on another dataset version
    (harness.run_dir / "dataset.json").write_text(json.dumps(recorded), encoding="utf-8")
    harness.world.interrupt_at_epoch = None
    with pytest.raises(TrainingError, match="mix two datasets"):
        harness.run()
    harness.run(TrainOptions(device="cpu", workers=0, restart=True))  # --restart starts over


# --------------------------------------------------------------------------- run records
def test_training_log_is_kept_and_logged(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    harness.run()
    log = harness.run_dir / "train.log"
    assert "test_run: fresh" in log.read_text(encoding="utf-8")
    assert "training/train.log" in only_run(harness).artifacts


def test_batch_override_reaches_training_and_evaluation(harness: Harness) -> None:
    harness.run(TrainOptions(device="cpu", workers=0, batch=2))
    assert harness.world.train_calls[0]["batch"] == 2
    assert harness.world.val_calls[0]["batch"] == 2


def test_effective_amp_and_batch_are_tagged(harness: Harness) -> None:
    run = harness.store.open(None, "r", {})
    EpochLogger(run).on_train_start(SimpleNamespace(amp=False, batch_size=4))
    assert isinstance(run, FakeTracker)
    assert run.run.tags["train.amp_effective"] == "false"
    assert run.run.tags["train.batch_effective"] == "4"


# --------------------------------------------------------------------------- CLI
@pytest.fixture
def root(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(harness.project.root))
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()
    yield harness.project.root
    get_settings.cache_clear()


def test_no_gpu_means_no_full_training(root: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:  # fmt: skip
    calls: list[TrainOptions] = []
    monkeypatch.setattr(cli, "run_training", lambda c, s, o: calls.append(o) or SimpleNamespace(metrics_file=Path("m")))  # fmt: skip
    monkeypatch.setattr(cli, "cuda_available", lambda: False)
    assert cli.main(["run", "--config", "configs/train/test.yaml"]) == 2
    assert "sees no CUDA GPU" in caplog.text
    assert cli.main(["run", "--config", "configs/train/test.yaml", "--device", "cpu"]) == 2
    assert "refusing to train" in caplog.text
    assert calls == []
    assert (
        cli.main(["run", "--config", "configs/train/test.yaml", "--device", "cpu", "--allow-cpu"])
        == 0
    )
    smoke = write_train_config_smoke(root)
    assert cli.main(["run", "--config", str(smoke), "--device", "cpu"]) == 0  # smoke test: allowed
    assert len(calls) == 2


def write_train_config_smoke(root: Path) -> Path:
    data = yaml.safe_load(
        (REPO_ROOT / "configs" / "train" / "smoke.yaml").read_text(encoding="utf-8")
    )
    path = root / "configs" / "train" / "smoke_test.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_with_a_gpu_options_reach_training(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[TrainOptions] = []
    monkeypatch.setattr(cli, "run_training", lambda c, s, o: seen.append(o) or SimpleNamespace(metrics_file=Path("m")))  # fmt: skip
    monkeypatch.setattr(cli, "cuda_available", lambda: True)
    assert (
        cli.main(["run", "--config", "configs/train/test.yaml", "--device", "0", "--batch", "4"])
        == 0
    )
    assert seen == [TrainOptions(device="0", batch=4)]
    with pytest.raises(SystemExit):
        cli.main(["run", "--config", "configs/train/test.yaml", "--batch", "0"])


def finished_run(root: Path, name: str, weights: str, map5095: float, run_id: str) -> Path:
    config = write_train_config(SimpleNamespace(root=root), f"{name}.yaml", experiment={"id": name, "name": name, "description": "x"}, model={"weights": weights})  # fmt: skip
    run_dir = root / "runs" / name
    run_dir.mkdir(parents=True)
    overall = {
        "precision": 0.5,
        "recall": 0.4,
        "f1": 0.44,
        "mAP50": map5095 * 2,
        "mAP50-95": map5095,
    }
    (run_dir / "metrics.json").write_text(json.dumps({"mlflow_run_id": run_id, "overall": overall}))
    (run_dir / "dataset.json").write_text(
        json.dumps({"manifest_md5": "m", "train_subset": {"selection_sha256": "s"}})
    )
    (run_dir / "roadvision_run.json").write_text(
        json.dumps({"mlflow_run_id": run_id, "status": "finished", "epochs_done": 50})
    )
    return config


def test_compare_ranks_experiments_on_validation(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configs = [
        finished_run(root, "E1_A", "yolo11n.pt", 0.21, "runA"),
        finished_run(root, "E1_B", "yolov8n.pt", 0.20, "runB"),
        finished_run(root, "E1_C", "yolov8s.pt", 0.24, "runC"),
    ]
    assert cli.main(["compare", "--config", *map(str, configs)]) == 0
    output = capsys.readouterr().out
    assert "best on validation mAP50-95: E1_C (yolov8s.pt)" in output
    assert output.index("E1_C") < output.index("E1_A") < output.index("E1_B")
    missing = write_train_config(SimpleNamespace(root=root), "late.yaml", experiment={"id": "x", "name": "late", "description": "x"})  # fmt: skip
    assert cli.main(["compare", "--config", str(configs[0]), str(missing)]) == 2


def test_export_packs_runs_and_a_consistent_store(harness: Harness, root: Path) -> None:
    harness.run()
    store = root / "mlflow"
    (store / "artifacts" / "1").mkdir(parents=True)
    (store / "artifacts" / "1" / "best.pt").write_bytes(b"weights")
    with sqlite3.connect(store / "mlflow.db") as connection:
        connection.execute("CREATE TABLE runs (run_uuid TEXT)")
        connection.execute("INSERT INTO runs VALUES ('run1')")
    out = root / "exports" / "handover.zip"
    assert cli.main(["export", "--out", str(out)]) == 0
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("roadvision-export/export_manifest.json"))
    assert {"roadvision-export/mlflow/mlflow.db", "roadvision-export/mlflow/artifacts/1/best.pt",
            "roadvision-export/runs/test_run/roadvision_run.json",
            "roadvision-export/runs/test_run/weights/best.pt",
            "roadvision-export/runs/test_run/metrics.json"} <= names  # fmt: skip
    entry = manifest["experiments"]["test_run"]
    assert entry["mlflow_run_id"] == harness.state()["mlflow_run_id"]
    assert entry["status"] == "finished" and entry["val_overall"]["mAP50"] == 0.40
    assert cli.main(["export", "--experiments", "nope"]) == 2


def test_cli_run_with_fakes_end_to_end_on_a_subset(harness: Harness, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    dev_harness(harness)
    monkeypatch.setattr(cli, "cuda_available", lambda: True)
    fakes = partial(run_training, model_factory=harness.world.factory, tracker_factory=harness.store.open, resumable=json_resumable)  # fmt: skip
    monkeypatch.setattr(cli, "run_training", fakes)
    assert cli.main(["run", "--config", "configs/train/test.yaml", "--device", "0"]) == 0
    assert harness.state()["status"] == "finished"


def test_time_boxed_colab_experiments_change_one_thing_each() -> None:
    e1 = _config("E1_yolo11n_640_rfs")
    c1 = _config("colab_E1_yolo11n_dev50_640")
    c2 = _config("colab_E2_yolo11n_dev50_640_continue")
    c3 = _config("colab_E3_yolo11n_dev50_tiles1024")
    # colab E1 = the E1 recipe on a 30-epoch schedule sized for a T4
    assert (c1.train.epochs, c1.train.patience, c1.train.batch, c1.train.imgsz) == (30, 10, 16, 640)
    assert c1.train.amp and c1.model.weights == "yolo11n.pt"
    shorter = {"epochs", "patience", "batch"}
    assert c1.train.model_dump(exclude=shorter) == e1.train.model_dump(exclude=shorter)
    assert c1.data == e1.data and c1.augmentation == e1.augmentation
    assert c1.data.train_subset == "dev50" and c1.data.tiles is None
    # colab E2 continues colab E1 from its DVC-versioned best.pt, up to 50 epochs in total
    assert c2.model.weights == f"models/checkpoints/{c1.experiment.name}/best.pt"
    assert c1.train.epochs + c2.train.epochs == 50
    assert c2.train.warmup_epochs == 0 and c2.train.lr0 * c2.train.lrf == pytest.approx(c1.train.lr0 * c1.train.lrf)  # fmt: skip
    tuned = {"epochs", "lr0", "lrf", "warmup_epochs"}
    assert c2.train.model_dump(exclude=tuned) == c1.train.model_dump(exclude=tuned)
    assert c2.data == c1.data and c2.augmentation == c1.augmentation
    # colab E3: the existing 1024 px tiles, nothing else
    assert c3.data.tiles == Path("data/processed/rdd2022_tiles1024") and c3.train.imgsz == 1024
    assert c3.data.model_dump(exclude={"tiles"}) == c1.data.model_dump(exclude={"tiles"})
    assert c3.train.model_dump(exclude={"imgsz"}) == c1.train.model_dump(exclude={"imgsz"})
    names = {c.experiment.name for c in (c1, c2, c3)}
    assert not names & {_config(n).experiment.name for n in ("E1_yolo11n_640_rfs", "yolo11n_baseline")}  # fmt: skip
