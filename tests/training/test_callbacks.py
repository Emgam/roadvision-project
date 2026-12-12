from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from roadvision.training.callbacks import (
    EVENTS,
    EpochLogger,
    EpochReport,
    TrainingPaused,
    f1_score,
    is_ultralytics_mlflow_callback,
    metric_name,
)

from .fakes import FakeRun, FakeTracker, ultralytics_mlflow_callback


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def trainer(epoch: int, *, stop: bool = False, seconds: float = 100.0, **extra: Any) -> Any:
    values = {
        "epoch": epoch,
        "stop": stop,
        "epoch_time": seconds,
        "metrics": {"metrics/precision(B)": 0.6, "metrics/recall(B)": 0.3},
        "fitness": 0.2,
        "best_fitness": 0.2,
        **extra,
    }
    return SimpleNamespace(**values)


def logger_for(**kwargs: Any) -> tuple[EpochLogger, FakeRun, list[EpochReport]]:
    run = FakeRun("r", "n", {})
    reports: list[EpochReport] = []
    return EpochLogger(FakeTracker(run), on_epoch=reports.append, **kwargs), run, reports


def test_metric_names_are_mlflow_safe() -> None:
    assert metric_name("metrics/mAP50-95(B)") == "val/mAP50-95"
    assert metric_name("metrics/precision(B)") == "val/precision"
    assert metric_name("train/box_loss") == "train/box_loss"
    assert metric_name("metrics/mAP50(M)") == "metrics/mAP50M"


def test_f1_handles_zero_precision_and_recall() -> None:
    assert f1_score(0.5, 0.5) == 0.5
    assert f1_score(0.0, 0.0) == 0.0
    assert f1_score(1.0, 0.5) == pytest.approx(2 / 3)


def test_only_ultralytics_mlflow_callbacks_are_detached() -> None:
    def ours(trainer: Any) -> None: ...

    theirs = ultralytics_mlflow_callback([])
    assert is_ultralytics_mlflow_callback(theirs)
    assert not is_ultralytics_mlflow_callback(ours)

    epoch_logger, _, _ = logger_for()
    callbacks = {"on_fit_epoch_end": [ours, theirs], "on_train_end": [theirs], "x": [ours]}
    epoch_logger.on_pretrain_routine_start(SimpleNamespace(callbacks=callbacks))
    assert callbacks == {"on_fit_epoch_end": [ours], "on_train_end": [], "x": [ours]}
    assert epoch_logger.removed_callbacks == 2


def test_attach_registers_every_event() -> None:
    added: list[str] = []
    epoch_logger, _, _ = logger_for()
    epoch_logger.attach(SimpleNamespace(add_callback=lambda event, cb: added.append(event)))
    assert tuple(added) == EVENTS


def test_epoch_metrics_combine_training_and_validation() -> None:
    epoch_logger, run, reports = logger_for()
    t = trainer(4, lr={"lr/pg0": 0.01}, tloss=[1.0, 2.0])
    t.label_loss_items = lambda loss, prefix: {f"{prefix}/box_loss": loss[0], "bad": "x"}
    epoch_logger.on_train_epoch_end(t)
    epoch_logger.on_fit_epoch_end(t)

    logged = {k: v[0] for k, v in run.metrics.items()}
    assert logged == {
        "lr/pg0": (5, 0.01),
        "train/box_loss": (5, 1.0),
        "val/precision": (5, 0.6),
        "val/recall": (5, 0.3),
        "val/f1": (5, pytest.approx(0.4)),
        "time/epoch_s": (5, 100.0),
        "time/eta_h": (5, 0.0),  # trainer.epochs defaults to the epoch reached
        "time/spent_h": (5, 100.0 / 3600),
    }
    assert reports == [EpochReport(epoch=5, seconds=100.0, is_best=True)]
    assert run.syncs == 1


def test_epoch_without_loss_logs_validation_only() -> None:
    epoch_logger, run, _ = logger_for()
    epoch_logger.on_train_epoch_end(trainer(0, tloss=None, lr=None))
    epoch_logger.on_fit_epoch_end(trainer(0))
    assert set(run.metrics) == {"val/precision", "val/recall", "val/f1", "time/epoch_s", "time/eta_h", "time/spent_h"}  # fmt: skip


def test_not_best_when_fitness_is_below_the_best_or_missing() -> None:
    epoch_logger, _, reports = logger_for()
    epoch_logger.on_fit_epoch_end(trainer(0, fitness=0.1, best_fitness=0.3))
    epoch_logger.on_fit_epoch_end(trainer(1, fitness=None, best_fitness=0.3))
    assert [r.is_best for r in reports] == [False, False]


def test_final_validation_after_the_loop_is_not_an_extra_epoch() -> None:
    epoch_logger, run, reports = logger_for()
    epoch_logger.on_fit_epoch_end(trainer(2, stop=True))
    epoch_logger.on_fit_epoch_end(trainer(3))  # Ultralytics' final_eval re-fires the event
    assert run.steps("val/precision") == [3]
    assert len(reports) == 1


def test_pause_when_the_next_epoch_would_overrun_the_budget() -> None:
    clock = Clock()
    epoch_logger, run, _ = logger_for(session_hours=1.0, clock=clock)
    for epoch in range(2):  # 1000 s per epoch: 1000 + 1000 and 2000 + 1000 fit in 3600
        clock.now += 1000
        epoch_logger.on_fit_epoch_end(trainer(epoch, seconds=1000.0))
    clock.now += 1000
    with pytest.raises(TrainingPaused, match="after epoch 3") as paused:
        epoch_logger.on_fit_epoch_end(trainer(2, seconds=1000.0))
    assert paused.value.epoch == 3
    assert run.steps("time/epoch_s") == [1, 2, 3]  # logged before pausing


def test_pause_uses_the_slowest_estimate() -> None:
    clock = Clock()
    epoch_logger, _, _ = logger_for(session_hours=1.0, clock=clock)
    clock.now += 600
    epoch_logger.on_fit_epoch_end(trainer(0, seconds=600.0))
    clock.now += 1600  # 2200 s elapsed: the mean (1100 s) fits, the last epoch (1600 s) not
    with pytest.raises(TrainingPaused):
        epoch_logger.on_fit_epoch_end(trainer(1, seconds=1600.0))


def test_no_pause_on_the_last_epoch_or_without_budget() -> None:
    clock = Clock()
    epoch_logger, _, _ = logger_for(session_hours=0.001, clock=clock)
    clock.now += 100
    epoch_logger.on_fit_epoch_end(trainer(0, stop=True))  # training ends anyway

    unlimited, _, _ = logger_for(clock=clock)
    clock.now += 10**6
    unlimited.on_fit_epoch_end(trainer(0))


def test_train_end_hook() -> None:
    ended: list[bool] = []
    epoch_logger = EpochLogger(FakeTracker(FakeRun("r", "n", {})), on_train_end=lambda: ended.append(True))  # fmt: skip
    epoch_logger.on_train_end(trainer(0))
    assert ended == [True]
