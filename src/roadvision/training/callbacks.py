"""Ultralytics callbacks that log each epoch to the tracker.

Ultralytics ships its own MLflow integration, but it changes MLflow's global tracking URI
and experiment, and on resume it re-logs parameters whose values changed, which MLflow
rejects; it then stops tracking silently. :class:`EpochLogger` therefore detaches it
for the run (without touching your global Ultralytics settings) and logs explicitly.

It can also pause a training cleanly before a time budget runs out (Kaggle sessions are
limited to 12 hours): it stops right after an epoch's checkpoint is written, while
``last.pt`` still carries the optimizer state, so the same command resumes it later.
Ultralytics' own ``time=`` argument is not used for this, because it stretches or
shrinks the learning-rate schedule to fit the time (which changes the result) and then
ends the training for good.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from roadvision.training.tracking import Tracker

ULTRALYTICS_NAMES = {
    "metrics/precision(B)": "val/precision",
    "metrics/recall(B)": "val/recall",
    "metrics/mAP50(B)": "val/mAP50",
    "metrics/mAP50-95(B)": "val/mAP50-95",
}
EVENTS = ("on_pretrain_routine_start", "on_train_epoch_end", "on_fit_epoch_end", "on_train_end")


class TrainingPaused(Exception):
    """Training stopped before the session time budget ran out; it can be resumed."""

    def __init__(self, epoch: int, hours: float) -> None:
        super().__init__(
            f"paused after epoch {epoch}: another epoch would not fit in {hours:g} hours. "
            "Run the same command again to continue."
        )
        self.epoch = epoch


@dataclass(frozen=True)
class EpochReport:
    """What the training loop reports after each epoch (for the run state file)."""

    epoch: int  # 1-based number of the epoch that just finished
    seconds: float  # its duration, validation included
    is_best: bool  # its weights were saved as best.pt


def metric_name(key: str) -> str:
    """Ultralytics key -> MLflow-safe name (parentheses are not allowed in metric names)."""
    return ULTRALYTICS_NAMES.get(key, key.replace("(", "").replace(")", ""))


def f1_score(precision: float, recall: float) -> float:
    total = precision + recall
    return 2 * precision * recall / total if total > 0 else 0.0


def _numeric(values: Mapping[str, Any]) -> dict[str, float]:
    result = {}
    for key, value in values.items():
        try:
            result[metric_name(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return result


def is_ultralytics_mlflow_callback(callback: object) -> bool:
    return getattr(callback, "__module__", "").endswith("callbacks.mlflow")


def _is_best(trainer: Any) -> bool:
    """Ultralytics writes best.pt in the epoch where ``fitness == best_fitness``."""
    fitness = getattr(trainer, "fitness", None)
    best = getattr(trainer, "best_fitness", None)
    if fitness is None or best is None:
        return False
    try:
        return float(fitness) == float(best)
    except (TypeError, ValueError):
        return False


class EpochLogger:
    """Logs losses, learning rates and validation metrics once per epoch (step = epoch)."""

    def __init__(
        self,
        tracker: Tracker,
        on_epoch: Callable[[EpochReport], None] | None = None,
        on_train_end: Callable[[], None] | None = None,
        session_hours: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tracker = tracker
        self._on_epoch = on_epoch
        self._on_train_end = on_train_end
        self._session_hours = session_hours
        self._clock = clock
        self._started = clock()  # the budget counts from here (just before training starts)
        self._epoch_seconds: list[float] = []
        self._train_metrics: dict[str, float] = {}
        self._loop_done = False
        self.removed_callbacks = 0

    def attach(self, model: Any) -> None:
        for event in EVENTS:
            model.add_callback(event, getattr(self, event))

    def on_pretrain_routine_start(self, trainer: Any) -> None:
        for event, callbacks in trainer.callbacks.items():
            kept = [cb for cb in callbacks if not is_ultralytics_mlflow_callback(cb)]
            self.removed_callbacks += len(callbacks) - len(kept)
            trainer.callbacks[event] = kept

    def on_train_epoch_end(self, trainer: Any) -> None:
        metrics = _numeric(getattr(trainer, "lr", None) or {})
        if getattr(trainer, "tloss", None) is not None:
            metrics.update(_numeric(trainer.label_loss_items(trainer.tloss, prefix="train")))
        self._train_metrics = metrics

    def on_fit_epoch_end(self, trainer: Any) -> None:
        if self._loop_done:
            # Ultralytics re-runs this event after the loop to validate best.pt; that
            # evaluation is logged separately as the final result, not as another epoch.
            return
        metrics = dict(self._train_metrics)
        metrics.update(_numeric(getattr(trainer, "metrics", None) or {}))
        if "val/precision" in metrics and "val/recall" in metrics:
            metrics["val/f1"] = f1_score(metrics["val/precision"], metrics["val/recall"])
        seconds = float(getattr(trainer, "epoch_time", 0.0) or 0.0)
        metrics["time/epoch_s"] = seconds
        step = int(trainer.epoch) + 1
        self.tracker.log_metrics(metrics, step=step)
        if self._on_epoch is not None:
            self._on_epoch(EpochReport(step, seconds, _is_best(trainer)))
        self.tracker.sync()
        self._epoch_seconds.append(seconds)
        if getattr(trainer, "stop", False):
            self._loop_done = True
        elif self._next_epoch_would_overrun():
            # The checkpoint of this epoch is already on disk (Ultralytics saves before
            # this event), and the loop has not finished, so last.pt is still resumable.
            raise TrainingPaused(step, float(self._session_hours or 0))

    def _next_epoch_would_overrun(self) -> bool:
        if self._session_hours is None or not self._epoch_seconds:
            return False
        elapsed = self._clock() - self._started
        mean = sum(self._epoch_seconds) / len(self._epoch_seconds)
        expected = max(mean, self._epoch_seconds[-1])
        return elapsed + expected > self._session_hours * 3600

    def on_train_end(self, trainer: Any) -> None:
        if self._on_train_end is not None:
            self._on_train_end()
