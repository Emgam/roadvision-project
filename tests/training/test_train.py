"""The training orchestration, with fake Ultralytics and a fake tracking store.

The run folder's state machine (fresh -> running -> trained -> finished), resuming into the
same MLflow run, and what gets logged where.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from roadvision.training.callbacks import TrainingPaused
from roadvision.training.train import (
    STATE_FILE,
    TrainingError,
    TrainOptions,
    resolve_weights,
)

from .builders import write_train_config
from .conftest import Harness
from .fakes import FakeRun, json_resumable

EPOCHS = 3


def only_run(harness: Harness) -> FakeRun:
    (run,) = harness.store.runs.values()
    return run


# --------------------------------------------------------------------------- fresh run
def test_fresh_run_trains_evaluates_and_finishes(harness: Harness) -> None:
    result = harness.run()

    run = only_run(harness)
    assert result.run_id == run.run_id
    assert run.status == "FINISHED"
    assert run.tags["status"] == "finished"
    assert run.tags["experiment_id"] == "T"
    assert harness.state() == {
        "experiment": "test_run",
        "config_sha256": run.params["config.sha256"],
        "mlflow_run_id": run.run_id,
        "status": "finished",
        "epochs_done": EPOCHS,
        "best_epoch": 2,  # fitness 0.10, 0.30, 0.20: epoch 2 was saved as best.pt
        "train_seconds": EPOCHS * harness.world.epoch_seconds,
        "sessions": 1,
        "stopping_reason": "max_epochs",  # all epochs ran (no early stopping)
        "gpu_mem_peak_gb": 0.0,  # no CUDA in the tests
        "git_commit": "unknown",  # the test project is not a Git repository
        "seconds_per_epoch": 2.0,  # the fake's epochs take 2 s
        "eta_hours": 0.0,
    }


def test_training_receives_exactly_the_experiment_settings(harness: Harness) -> None:
    harness.run(TrainOptions(device="0", workers=2))

    model, _evaluator = harness.world.models
    assert model.weights == harness.project.root / "models" / "pretrained" / "yolo11n.pt"
    (call,) = harness.world.train_calls
    config = yaml.safe_load(harness.config.read_text(encoding="utf-8"))
    expected = {**config["train"], **config["augmentation"]}
    del expected["albumentations"]  # "default": Ultralytics' own pipeline, no argument
    assert call == {
        **expected,
        "plots": True,
        "cls_pw": 0.0,  # supported since Ultralytics 8.4.68; 0 = no class weights
        "data": str(harness.project.dataset_yaml),
        "save_dir": str(harness.run_dir),
        "device": "0",
        "workers": 2,
    }


def test_every_reproducibility_parameter_is_logged(harness: Harness) -> None:
    harness.run()

    params = only_run(harness).params
    config = yaml.safe_load(harness.config.read_text(encoding="utf-8"))
    for section in ("train", "augmentation"):
        for key, value in config[section].items():
            assert params[f"{section}.{key}"] == str(value), key
    assert params["model.weights"] == "yolo11n.pt"
    assert params["experiment.name"] == "test_run"
    assert params["data.dataset"] == "data/processed/rdd2022_yolo/dataset.yaml"
    assert params["dataset.train_images"] == "12"
    assert params["dataset.val_images"] == "6"
    assert params["dataset.classes"] == "D00,D10,D20,D40"
    assert len(params["dataset.manifest_md5"]) == 32
    assert params["config.file"] == "test.yaml"
    assert len(params["config.sha256"]) == 64
    for key in ("code.git_commit", "code.git_dirty", "env.python", "env.device", "env.torch"):
        assert params[key], key


def test_each_epoch_is_logged_once_at_its_own_step(harness: Harness) -> None:
    harness.run()

    run = only_run(harness)
    for key in (
        "train/box_loss",
        "train/cls_loss",
        "lr/pg0",
        "val/precision",
        "val/recall",
        "val/mAP50",
        "val/mAP50-95",
        "val/f1",
        "val/box_loss",
        "time/epoch_s",
    ):
        assert run.steps(key) == [1, 2, 3], key
    assert run.metrics["val/mAP50-95"] == [(1, 0.10), (2, 0.30), (3, 0.20)]
    assert run.last("val/f1") == pytest.approx(2 * 0.5 * 0.4 / 0.9)
    assert not any("(" in key for key in run.metrics)
    assert harness.world.ultralytics_mlflow_calls == []  # Ultralytics' integration detached
    assert run.tags["ultralytics_mlflow_callbacks_removed"] == "1"
    assert run.syncs >= EPOCHS  # the mirror is refreshed after every epoch


def test_final_metrics_come_from_evaluating_best_pt(harness: Harness) -> None:
    result = harness.run()

    (call,) = harness.world.val_calls
    assert call["weights"] == str(harness.run_dir / "weights" / "best.pt")
    assert call["split"] == "val"
    assert call["data"] == str(harness.project.dataset_yaml)
    assert call["save_dir"] == str(harness.run_dir / "eval_val")
    run = only_run(harness)
    assert run.last("final/val/mAP50") == 0.40
    assert run.last("final/val/mAP50-95") == 0.20
    assert run.last("final/val/AP50/D20") == 0.40
    assert "final/val/AP50/D10" not in run.metrics  # absent from the split: not reported
    assert run.last("final/latency_ms_per_image") == 10.0
    assert run.last("final/fps") == 100.0
    assert run.last("final/best_epoch") == 2.0
    assert run.last("final/epochs_trained") == 3.0
    assert run.last("final/training_duration_s") == 6.0
    assert run.last("final/parameters") == 2_600_000
    assert run.last("final/model_size_mb") > 0
    assert result.evaluation.overall["mAP50"] == 0.40

    summary = json.loads(result.metrics_file.read_text(encoding="utf-8"))
    assert summary["mlflow_run_id"] == run.run_id
    assert summary["weights"] == "best.pt"
    assert summary["overall"] == result.evaluation.overall
    assert summary["per_class"]["D00"]["instances"] == 7
    assert summary["dataset"]["manifest_md5"] == run.params["dataset.manifest_md5"]


def test_results_weights_and_setup_are_logged_as_artifacts(harness: Harness) -> None:
    harness.run()

    artifacts = set(only_run(harness).artifacts)
    assert {
        "weights/best.pt",
        "setup/test.yaml",
        "setup/dataset.json",
        "setup/environment.json",
        "training/results.csv",
        "training/results.png",
        "training/args.yaml",
        "training/metrics.json",
        "evaluation/val/confusion_matrix.png",
    } <= artifacts
    assert f"training/{STATE_FILE}" not in artifacts
    assert "weights/last.pt" in artifacts  # both checkpoints travel with the run


def test_albumentations_off_is_passed_as_an_empty_pipeline(harness: Harness) -> None:
    config = write_train_config(harness.project, augmentation={"albumentations": "off"})
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run(config=config)
    harness.world.interrupt_at_epoch = None
    harness.run(config=config)

    fresh, resumed = harness.world.train_calls
    assert fresh["augmentations"] == []
    assert resumed["augmentations"] == []
    assert "albumentations" not in fresh


# --------------------------------------------------------------------------- resume
def test_interrupted_training_resumes_into_the_same_mlflow_run(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()

    run = only_run(harness)
    assert run.status == "KILLED"
    assert run.tags["status"] == "interrupted"
    assert harness.state()["status"] == "running"
    assert harness.state()["epochs_done"] == 1
    assert json_resumable(harness.run_dir / "weights" / "last.pt")

    harness.world.interrupt_at_epoch = None
    result = harness.run()

    assert result.run_id == run.run_id
    assert harness.store.opened == [None, run.run_id]
    assert run.status == "FINISHED"
    for key in ("val/mAP50", "train/box_loss", "time/epoch_s"):
        assert run.steps(key) == [1, 2, 3], key
    _, resumed = harness.world.train_calls
    assert resumed == {
        "resume": True,
        "data": str(harness.project.dataset_yaml),
        "save_dir": str(harness.run_dir),
        "device": "cpu",
        "workers": 0,
    }  # every learning setting comes from the checkpoint
    assert harness.world.models[1].weights == harness.run_dir / "weights" / "last.pt"
    state = harness.state()
    assert state["sessions"] == 2
    assert state["epochs_done"] == 3
    assert state["train_seconds"] == 3 * harness.world.epoch_seconds
    assert run.tags["sessions"] == "2"


def test_session_budget_pauses_after_a_saved_epoch(harness: Harness) -> None:
    budget = TrainOptions(device="cpu", workers=0, session_hours=1e-6)
    with pytest.raises(TrainingPaused) as paused:
        harness.run(budget)

    assert paused.value.epoch == 1
    run = only_run(harness)
    assert run.status == "KILLED"
    assert run.tags["status"] == "paused"
    assert harness.state()["status"] == "running"
    assert json_resumable(harness.run_dir / "weights" / "last.pt")
    assert harness.world.val_calls == []  # no evaluation of a half-trained model

    with pytest.raises(TrainingPaused):
        harness.run(budget)  # one more epoch per session
    assert harness.state()["epochs_done"] == 2

    harness.run()
    assert run.status == "FINISHED"
    assert run.steps("val/mAP50") == [1, 2, 3]


def test_a_budget_that_fits_does_not_pause(harness: Harness) -> None:
    harness.run(TrainOptions(session_hours=1.0))
    assert only_run(harness).status == "FINISHED"


def test_trained_but_not_evaluated_run_is_only_evaluated(harness: Harness) -> None:
    harness.world.fail_val = True
    with pytest.raises(RuntimeError, match="validation crashed"):
        harness.run()

    run = only_run(harness)
    assert run.status == "FAILED"
    assert run.tags["status"] == "evaluation_failed"
    assert harness.state()["status"] == "trained"

    harness.world.fail_val = False
    harness.run()
    assert len(harness.world.train_calls) == 1  # not trained again
    assert run.status == "FINISHED"
    assert harness.state()["status"] == "finished"


def test_finished_checkpoint_without_state_update_is_evaluated_not_resumed(
    harness: Harness,
) -> None:
    """Ultralytics finished (optimizer stripped) but the process died before saving state."""
    harness.run()
    state = harness.state()
    state["status"] = "running"
    (harness.run_dir / STATE_FILE).write_text(json.dumps(state), encoding="utf-8")

    harness.run()
    assert len(harness.world.train_calls) == 1  # resume=True would restart from scratch
    assert len(harness.world.val_calls) == 2


def test_lost_tracking_store_starts_a_linked_run_with_all_parameters(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    lost = only_run(harness).run_id
    harness.store.lose(lost)

    harness.world.interrupt_at_epoch = None
    result = harness.run()

    run = only_run(harness)
    assert result.run_id == run.run_id != lost
    assert run.tags["continues_lost_run"] == lost
    assert run.params["train.epochs"] == "3"
    assert harness.state()["mlflow_run_id"] == run.run_id


def test_failed_training_is_marked_failed_and_stays_resumable(harness: Harness) -> None:
    harness.world.fail_at_epoch = 3
    with pytest.raises(RuntimeError, match="out of memory"):
        harness.run()

    run = only_run(harness)
    assert run.status == "FAILED"
    assert run.tags["status"] == "failed"
    assert harness.state()["status"] == "running"
    harness.world.fail_at_epoch = None
    harness.run()
    assert run.status == "FINISHED"
    assert run.steps("val/mAP50") == [1, 2, 3]


# --------------------------------------------------------------------------- refusals
def test_finished_run_is_not_trained_again(harness: Harness) -> None:
    harness.run()
    with pytest.raises(TrainingError, match="--restart"):
        harness.run()
    assert len(harness.world.train_calls) == 1


def test_restart_keeps_the_old_folder_and_starts_a_new_run(harness: Harness) -> None:
    first = harness.run()
    second = harness.run(TrainOptions(restart=True))

    assert second.run_id != first.run_id
    kept = [p for p in harness.project.runs.iterdir() if p.name.startswith("test_run.old-")]
    assert len(kept) == 1
    assert json.loads((kept[0] / STATE_FILE).read_text(encoding="utf-8"))["status"] == "finished"
    assert harness.state()["mlflow_run_id"] == second.run_id


def test_changed_config_is_refused_until_restart(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    harness.world.interrupt_at_epoch = None
    write_train_config(harness.project, train={"lr0": 0.02})

    with pytest.raises(TrainingError, match="config changed"):
        harness.run()
    harness.run(TrainOptions(restart=True))
    assert harness.world.train_calls[-1]["lr0"] == 0.02
    assert "resume" not in harness.world.train_calls[-1]


def test_leftover_folder_without_state_is_kept_aside(harness: Harness) -> None:
    harness.run_dir.mkdir(parents=True)
    (harness.run_dir / "notes.txt").write_text("someone else's files", encoding="utf-8")

    harness.run()
    (kept,) = [p for p in harness.project.runs.iterdir() if p.name.startswith("test_run.old-")]
    assert (kept / "notes.txt").is_file()


def test_running_state_without_checkpoint_starts_over(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 1  # before the first checkpoint
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    assert not (harness.run_dir / "weights" / "last.pt").exists()

    harness.world.interrupt_at_epoch = None
    harness.run()
    assert "resume" not in harness.world.train_calls[-1]
    assert len(harness.store.runs) == 2  # the empty first run stays as KILLED


def test_missing_dataset_explains_how_to_get_it(harness: Harness) -> None:
    harness.project.dataset_yaml.unlink()
    with pytest.raises(Exception, match="roadvision-data restore"):
        harness.run()
    assert harness.store.runs == {}


# --------------------------------------------------------------------------- subset
def test_subset_trains_on_a_fixed_sample(harness: Harness) -> None:
    config = write_train_config(harness.project, data={"subset": {"train": 5, "val": 3}})
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run(config=config)
    lists = {s: (harness.run_dir / "subset" / f"{s}.txt").read_text() for s in ("train", "val")}
    harness.world.interrupt_at_epoch = None
    harness.run(config=config)

    subset_yaml = harness.run_dir / "subset" / "subset.yaml"
    assert harness.world.train_calls[0]["data"] == str(subset_yaml)
    assert harness.world.train_calls[1]["data"] == str(subset_yaml)
    assert harness.world.val_calls[0]["data"] == str(subset_yaml)
    for split, count in (("train", 5), ("val", 3)):
        text = (harness.run_dir / "subset" / f"{split}.txt").read_text()
        assert text == lists[split]  # identical after resuming
        assert len(text.splitlines()) == count
    assert only_run(harness).params["data.subset.train"] == "5"


# --------------------------------------------------------------------------- helpers
def test_pretrained_weights_resolve_to_models_pretrained(tmp_path: Path) -> None:
    assert resolve_weights("yolo11s.pt", tmp_path) == tmp_path / "models/pretrained/yolo11s.pt"
    assert resolve_weights("custom/w.pt", tmp_path) == tmp_path / "custom/w.pt"
    absolute = (tmp_path / "elsewhere" / "w.pt").resolve()
    assert resolve_weights(str(absolute), tmp_path) == absolute


# --------------------------------------------------------------------------- real MLflow
def test_real_mlflow_store_records_an_interrupted_and_resumed_run(harness: Harness) -> None:
    """Fake Ultralytics, real MLflow (skipped where MLflow is not installed)."""
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    from roadvision.training.tracking import LocalStore, MlflowTracker

    root = harness.project.root
    settings = harness.settings(mlflow_dir=root / "local" / "mlflow", mlflow_mirror=root / "drive")
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run(settings=settings, tracker_factory=MlflowTracker.open)
    harness.world.interrupt_at_epoch = None
    result = harness.run(settings=settings, tracker_factory=MlflowTracker.open)

    for store in (settings.mlflow_path, root / "drive"):  # the local store and its mirror
        client = MlflowClient(tracking_uri=LocalStore(store).tracking_uri)
        run = client.get_run(result.run_id)
        assert run.info.status == "FINISHED"
        assert run.info.run_name == "test_run"
        assert run.data.tags["status"] == "finished"
        assert run.data.params["train.epochs"] == str(EPOCHS)
        assert run.data.params["config.sha256"] == harness.state()["config_sha256"]
        history = client.get_metric_history(result.run_id, "val/mAP50-95")
        assert sorted((m.step, m.value) for m in history) == [(1, 0.10), (2, 0.30), (3, 0.20)]
        assert run.data.metrics["final/val/AP50/D20"] == 0.40
        assert run.data.metrics["final/best_epoch"] == 2
        local = MlflowClient(tracking_uri=LocalStore(settings.mlflow_path).tracking_uri)
        artifacts = [f.path for f in local.list_artifacts(result.run_id, "weights")]
        assert "weights/best.pt" in artifacts
        assert "weights/last.pt" in artifacts
    evaluation = {f.path for f in local.list_artifacts(result.run_id, "evaluation/val")}
    assert "evaluation/val/confusion_matrix.png" in evaluation
    (experiment,) = [e for e in local.search_experiments() if e.name == "roadvision"]
    assert len(local.search_runs([experiment.experiment_id])) == 1  # one run, two sessions


def test_restarts_within_one_second_keep_every_old_folder(harness: Harness) -> None:
    harness.run()
    harness.run(TrainOptions(restart=True))
    harness.run(TrainOptions(restart=True))
    kept = [p for p in harness.project.runs.iterdir() if p.name.startswith("test_run.old-")]
    assert len(kept) == 2
    assert len(harness.store.runs) == 3
