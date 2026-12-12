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

Time is measured, never assumed: after each epoch it logs the epoch's duration and the
remaining time at that pace (``time/eta_h``, an upper bound since early stopping may end
sooner), and after ``estimate_after`` epochs it states the estimate once in the log. With a
total budget (``budget_hours``, summed epoch durations over every session) it ends the
training for good, as early stopping does, when the next epoch would exceed it: the run is
finished and evaluated with fewer epochs, recorded as ``stopping_reason=time_budget``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from roadvision.training.tracking import Tracker
from roadvision.utils.log import get_logger

logger = get_logger(__name__)

MemoryProbe = Callable[[], float | None]


class DatasetSizeMismatch(RuntimeError):
    """Ultralytics loaded another number of training images than the list holds."""


def cuda_memory_gb() -> float | None:  # pragma: no cover - needs torch with CUDA
    """Peak GPU memory reserved by PyTorch since the last call, in GB (None without CUDA).

    The same quantity Ultralytics prints as ``GPU_mem``, but the per-epoch peak.
    """
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    peak = torch.cuda.max_memory_reserved() / 1e9
    torch.cuda.reset_peak_memory_stats()
    return peak


def _dataset_length(trainer: Any) -> int | None:
    loader = getattr(trainer, "train_loader", None)
    dataset = getattr(loader, "dataset", None)
    try:
        return len(dataset) if dataset is not None else None  # type: ignore[arg-type]
    except TypeError:
        return None


def _class_weights(trainer: Any) -> list[float] | None:
    """Per-class loss weights Ultralytics stored on the model (``cls_pw``), if exposed."""
    model = getattr(trainer, "model", None)
    model = getattr(model, "module", model)  # DDP wrapper
    weights = getattr(model, "class_weights", None)
    if weights is None:
        return None
    try:
        values = weights.tolist() if hasattr(weights, "tolist") else list(weights)
        return [float(v) for v in values]
    except (TypeError, ValueError):
        return None


ULTRALYTICS_NAMES = {
    "metrics/precision(B)": "val/precision",
    "metrics/recall(B)": "val/recall",
    "metrics/mAP50(B)": "val/mAP50",
    "metrics/mAP50-95(B)": "val/mAP50-95",
}
EVENTS = (
    "on_pretrain_routine_start",
    "on_train_start",
    "on_train_epoch_end",
    "on_fit_epoch_end",
    "on_train_end",
)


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
    gpu_mem_gb: float | None = None  # peak GPU memory reserved during the epoch
    stopping_reason: str | None = None  # set on the last epoch: max_epochs / early_stopping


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
        expected_train_images: int | None = None,
        strict_train_images: bool = False,
        memory_probe: MemoryProbe = cuda_memory_gb,
        class_names: Mapping[int, str] | None = None,
        budget_hours: float | None = None,
        spent_seconds: float = 0.0,
        estimate_after: int = 3,
    ) -> None:
        self.tracker = tracker
        self._on_epoch = on_epoch
        self._on_train_end = on_train_end
        self._session_hours = session_hours
        self._clock = clock
        self._expected_images = expected_train_images
        self._strict_images = strict_train_images
        self._memory_probe = memory_probe
        self._class_names = dict(class_names or {})
        self._budget_hours = budget_hours
        self._spent = spent_seconds  # epoch time of earlier sessions (the run state's)
        self._estimate_after = estimate_after
        self.eta_hours: float | None = None
        self.seconds_per_epoch: float | None = None
        self._pace_epochs = 0
        self.stopping_reason: str | None = None
        self.peak_memory_gb: float | None = None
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

    def on_train_start(self, trainer: Any) -> None:
        """Record what Ultralytics actually uses, which can differ from the config.

        Its AMP check turns mixed precision off on some GPUs (e.g. GTX 16xx), and the batch
        may be overridden on the command line or chosen automatically.
        """
        facts = {}
        if getattr(trainer, "amp", None) is not None:
            facts["train.amp_effective"] = str(bool(trainer.amp)).lower()
        if getattr(trainer, "batch_size", None) is not None:
            facts["train.batch_effective"] = str(trainer.batch_size)
        loaded = _dataset_length(trainer)
        facts["train.images_loaded"] = str(loaded) if loaded is not None else "unknown"
        weights = _class_weights(trainer)
        if weights is not None:
            for class_id, weight in enumerate(weights):
                name = self._class_names.get(class_id, str(class_id))
                facts[f"train.class_weight.{name}"] = f"{weight:.4f}"
        self.tracker.set_tags(facts)
        expected = self._expected_images
        if expected is not None and loaded is not None and loaded != expected:
            message = f"Ultralytics loaded {loaded} training images, the list holds {expected}"
            if self._strict_images:  # resampled list: repeats must survive
                raise DatasetSizeMismatch(
                    message + ": repeated lines were dropped, so sampling would not be applied"
                )
            self.tracker.set_tags({"train.images_warning": message})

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
        memory = self._memory_probe()
        if memory is not None:
            metrics["gpu/mem_reserved_gb"] = memory
            self.peak_memory_gb = max(memory, self.peak_memory_gb or 0.0)
        step = int(trainer.epoch) + 1
        epochs = int(getattr(trainer, "epochs", step) or step)
        self._epoch_seconds.append(seconds)
        self._spent += seconds
        # the pace now: the last 5 epochs, leaving out this session's first (it warms up)
        recent = self._epoch_seconds[1:][-5:] or self._epoch_seconds
        pace = sum(recent) / len(recent)
        self._pace_epochs = len(recent)
        self.seconds_per_epoch = pace
        self.eta_hours = max(0, epochs - step) * pace / 3600
        metrics["time/eta_h"] = self.eta_hours
        metrics["time/spent_h"] = self._spent / 3600
        stopped = bool(getattr(trainer, "stop", False))
        if stopped:  # Ultralytics stops after the last epoch, or when patience runs out
            self.stopping_reason = "max_epochs" if step >= epochs else "early_stopping"
        elif self._budget_would_overrun(seconds):
            # Ultralytics checks `stop` right after this event: it ends the loop, then
            # validates best.pt, as after early stopping.
            trainer.stop = True
            stopped = True
            self.stopping_reason = "time_budget"
            logger.warning(
                f"time budget: {self._spent / 3600:.2f} h trained of {self._budget_hours:g} h, and "
                f"an epoch takes {pace / 60:.1f} min: training ends after epoch {step} of {epochs}"
            )
        if len(self._epoch_seconds) == self._estimate_after and not stopped:
            self._announce(step, epochs, pace)
        self.tracker.log_metrics(metrics, step=step)
        if self._on_epoch is not None:
            self._on_epoch(EpochReport(step, seconds, _is_best(trainer), memory, self.stopping_reason))  # fmt: skip
        self.tracker.sync()
        if stopped:
            self.tracker.set_tags({"train.stopping_reason": self.stopping_reason or ""})
            self._loop_done = True
        elif self._next_epoch_would_overrun():
            # The checkpoint of this epoch is already on disk (Ultralytics saves before
            # this event), and the loop has not finished, so last.pt is still resumable.
            raise TrainingPaused(step, float(self._session_hours or 0))

    def _announce(self, step: int, epochs: int, pace: float) -> None:
        """The measured estimate, once, with what will happen against each budget."""
        message = (
            f"measured {pace / 60:.1f} min per epoch (validation included) over the last "
            f"{self._pace_epochs} epochs: the remaining {epochs - step} epochs "
            f"need at most {self.eta_hours or 0:.1f} h"
        )
        if self._session_hours is not None:
            left = self._session_hours - (self._clock() - self._started) / 3600
            if (self.eta_hours or 0) > left:
                message += (
                    f"; this session has {left:.1f} h left, so it will pause after about "
                    f"{int(left * 3600 // pace)} more epochs (run the same command to resume)"
                )
        if self._budget_hours is not None:
            left = self._budget_hours - self._spent / 3600
            if (self.eta_hours or 0) > left:
                message += (
                    f"; the total budget ({self._budget_hours:g} h) allows about "
                    f"{int(max(0.0, left) * 3600 // pace)} more: training will end early "
                    "(time_budget) and the model is still evaluated"
                )
        logger.info(message)
        self.tracker.set_tags({"train.estimate": message})

    def _budget_would_overrun(self, last: float) -> bool:
        if self._budget_hours is None:
            return False
        mean = sum(self._epoch_seconds) / len(self._epoch_seconds)
        return self._spent + max(mean, last) > self._budget_hours * 3600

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
