"""Real YOLO training with Ultralytics, PyTorch and MLflow on the CPU (one to a few minutes).

Deselected by default; run with ``python -m pytest -m slow``. The first run downloads
yolo11n.pt (5 MB) into models/pretrained/, where the smoke and baseline runs find it too.
The dataset is synthetic (dark rectangles on grey noise): the numbers mean nothing, the
test checks that every stage works and that the run can be paused and resumed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from roadvision.training.callbacks import TrainingPaused
from roadvision.training.tracking import LocalStore
from roadvision.training.train import (
    TrainOptions,
    checkpoint_is_resumable,
    run_training,
)
from roadvision.utils.settings import Settings

from .builders import NAMES, REPO_ROOT, build_yolo_project, write_train_config

pytestmark = pytest.mark.slow


def test_real_training_pauses_resumes_and_evaluates(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    project = build_yolo_project(
        tmp_path / "project", counts={"train": 16, "val": 8, "test": 2}, image_size=128
    )
    weights = REPO_ROOT / "models" / "pretrained" / "yolo11n.pt"
    config = write_train_config(
        project,
        model={"weights": str(weights)},
        train={"epochs": 2, "imgsz": 64, "batch": 4},
    )
    settings = Settings(project_root=project.root, _env_file=None)
    run_dir = project.runs / "test_run"

    # Session 1: a tiny budget pauses after the first epoch, with a resumable checkpoint.
    with pytest.raises(TrainingPaused):
        run_training(config, settings, TrainOptions(device="cpu", workers=0, session_hours=1e-6))
    last = run_dir / "weights" / "last.pt"
    assert checkpoint_is_resumable(last)
    assert not (run_dir / "metrics.json").exists()

    # Session 2: the same call resumes epoch 2, then evaluates best.pt.
    result = run_training(config, settings, TrainOptions(device="cpu", workers=0))

    assert not checkpoint_is_resumable(last)  # Ultralytics stripped it: training is over
    overall = result.evaluation.overall
    assert set(overall) == {"precision", "recall", "f1", "mAP50", "mAP50-95"}
    assert all(0.0 <= value <= 1.0 for value in overall.values())
    assert set(result.evaluation.per_class) <= set(NAMES.values())
    assert result.evaluation.latency_ms > 0
    assert result.evaluation.extra["parameters"] > 1e6
    assert result.evaluation.extra["model_size_mb"] > 1
    assert result.metrics_file.is_file()
    assert any(p.name.startswith("confusion_matrix") for p in (run_dir / "eval_val").iterdir())

    client = MlflowClient(tracking_uri=LocalStore(settings.mlflow_path).tracking_uri)
    run = client.get_run(result.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["sessions"] == "2"
    assert run.data.params["train.epochs"] == "2"
    assert run.data.params["env.ultralytics"] != "not installed"
    steps = sorted(m.step for m in client.get_metric_history(result.run_id, "val/mAP50"))
    assert steps == [1, 2]  # one value per epoch across both sessions, none for final_eval
    for key in ("train/box_loss", "lr/pg0", "val/f1", "time/epoch_s"):
        assert sorted(m.step for m in client.get_metric_history(result.run_id, key)) == [1, 2]
    assert run.data.metrics["final/val/mAP50"] == pytest.approx(overall["mAP50"])
    assert run.data.metrics["final/epochs_trained"] == 2
    assert run.data.metrics["final/training_duration_s"] > 0
    assert {"weights", "setup", "training", "evaluation"} <= {
        f.path for f in client.list_artifacts(result.run_id)
    }
    assert [f.path for f in client.list_artifacts(result.run_id, "weights")] == ["weights/best.pt"]
    (experiment,) = [e for e in client.search_experiments() if e.name == "roadvision"]
    assert len(client.search_runs([experiment.experiment_id])) == 1
