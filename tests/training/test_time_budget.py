"""Time-boxed training: measured pace and estimate, a total budget, out-of-memory, disk cache."""

from __future__ import annotations

import hashlib
import logging
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from roadvision.training import cli
from roadvision.training.callbacks import TrainingPaused
from roadvision.training.train import TrainingError, TrainOptions, run_training
from roadvision.utils.settings import get_settings

from .builders import write_train_config
from .conftest import Harness
from .fakes import json_resumable


def only_run(harness: Harness) -> Any:
    (run,) = harness.store.runs.values()
    return run


def five_epochs(harness: Harness, **changes: Any) -> None:
    harness.config = write_train_config(harness.project, train={"epochs": 5, "patience": 5}, **changes)  # fmt: skip


def test_pace_and_remaining_time_are_measured_and_announced_once(harness: Harness, caplog: pytest.LogCaptureFixture) -> None:  # fmt: skip
    five_epochs(harness)
    harness.world.epoch_seconds = 600.0
    with caplog.at_level(logging.INFO):
        harness.run()
    run = only_run(harness)
    assert [round(v, 3) for _, v in run.metrics["time/eta_h"]] == [0.667, 0.5, 0.333, 0.167, 0.0]
    assert run.last("time/spent_h") == pytest.approx(5 * 600 / 3600)
    assert "measured 10.0 min per epoch" in run.tags["train.estimate"]
    assert "remaining 2 epochs need at most 0.3 h" in run.tags["train.estimate"]
    assert caplog.text.count("measured 10.0 min per epoch") == 1
    state = harness.state()
    assert state["seconds_per_epoch"] == 600.0 and state["eta_hours"] == 0.0


def test_a_total_budget_ends_training_early_and_the_model_is_still_evaluated(harness: Harness) -> None:  # fmt: skip
    five_epochs(harness)
    harness.world.epoch_seconds = 1000.0
    harness.run(TrainOptions(device="cpu", workers=0, max_hours=2500 / 3600))
    state = harness.state()
    assert state["epochs_done"] == 2  # after 2: 2000 s spent, a third would reach 3000 > 2500
    assert state["stopping_reason"] == "time_budget" and state["status"] == "finished"
    run = only_run(harness)
    assert run.status == "FINISHED" and run.tags["train.stopping_reason"] == "time_budget"
    assert harness.world.val_calls, "best.pt is evaluated as for any finished run"


def test_the_budget_counts_the_epochs_of_earlier_sessions(harness: Harness) -> None:
    five_epochs(harness)
    harness.world.epoch_seconds = 1000.0
    with pytest.raises(TrainingPaused):  # session 1: one epoch, then the session budget
        harness.run(TrainOptions(device="cpu", workers=0, session_hours=900 / 3600))
    assert harness.state()["train_seconds"] == 1000.0
    harness.run(TrainOptions(device="cpu", workers=0, max_hours=3500 / 3600))
    state = harness.state()
    assert state["epochs_done"] == 3 and state["stopping_reason"] == "time_budget"


def test_the_estimate_says_what_each_budget_will_do() -> None:
    from types import SimpleNamespace

    from roadvision.training.callbacks import EpochLogger

    from .fakes import FakeRun, FakeTracker

    now = [0.0]
    run = FakeRun("r", "n", {})
    epochs = EpochLogger(FakeTracker(run), session_hours=1.0, budget_hours=1.0, clock=lambda: now[0], memory_probe=lambda: None)  # fmt: skip
    for epoch in range(3):  # 15 min each, 10 planned: 7 left need 1.75 h
        now[0] += 900
        epochs.on_fit_epoch_end(SimpleNamespace(epoch=epoch, epochs=10, epoch_time=900.0, stop=False, metrics={}, fitness=0.1, best_fitness=0.2))  # fmt: skip
    message = run.tags["train.estimate"]
    assert "the remaining 7 epochs need at most 1.8 h" in message
    assert "this session has 0.2 h left, so it will pause after about 1 more epochs" in message
    assert "the total budget (1 h) allows about 1 more: training will end early" in message


def test_disk_cache_is_requested_at_the_start_only(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run(TrainOptions(device="cpu", workers=0, cache="disk"))
    harness.world.interrupt_at_epoch = None
    harness.run(TrainOptions(device="cpu", workers=0, cache="disk"))
    fresh, resumed = harness.world.train_calls
    assert fresh["cache"] == "disk" and "cache" not in resumed and resumed["resume"] is True
    assert only_run(harness).tags["train.cache"] == "disk"


def test_out_of_memory_exits_with_4_and_a_smaller_batch_resumes(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(harness.project.root))
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "WARNING")
    monkeypatch.setattr(cli, "cuda_available", lambda: True)
    get_settings.cache_clear()
    fakes = partial(run_training, model_factory=harness.world.factory, tracker_factory=harness.store.open, resumable=json_resumable)  # fmt: skip
    monkeypatch.setattr(cli, "run_training", fakes)
    config = str(harness.config)
    harness.world.fail_at_epoch = 2  # the fake raises RuntimeError("CUDA out of memory")
    try:
        assert cli.main(["run", "--config", config, "--device", "0", "--batch", "16"]) == 4
        harness.world.fail_at_epoch = None
        assert cli.main(["run", "--config", config, "--device", "0", "--batch", "8"]) == 0
    finally:
        get_settings.cache_clear()
    first, second = harness.world.train_calls
    assert first["batch"] == 16 and second == {**second, "resume": True, "batch": 8}
    assert harness.state()["status"] == "finished" and harness.state()["sessions"] == 2


def test_other_runtime_errors_are_not_mistaken_for_out_of_memory() -> None:
    assert cli.is_cuda_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert not cli.is_cuda_out_of_memory(RuntimeError("validation crashed"))
    oom = type("OutOfMemoryError", (RuntimeError,), {})
    assert cli.is_cuda_out_of_memory(oom("allocation failed"))


def test_a_run_that_starts_from_another_runs_model(harness: Harness) -> None:
    weights = "models/checkpoints/colab_E1/best.pt"
    harness.config = write_train_config(harness.project, model={"weights": weights})
    with pytest.raises(TrainingError, match="starts from another run's model"):
        harness.run()
    assert harness.store.runs == {}, "refused before any MLflow run is created"
    path = harness.project.root / weights
    path.parent.mkdir(parents=True)
    path.write_text('{"epoch": -1, "optimizer": null}', encoding="utf-8")
    harness.run()
    run = only_run(harness)
    assert run.params["model.weights_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert Path(harness.world.models[0].weights) == path
