"""Turn an Ultralytics validation result into the metrics this project reports.

Ultralytics' per-class arrays (``box.p``, ``box.r``, ``box.f1``, ``box.ap50``, ``box.ap``)
are indexed by *position* in ``box.ap_class_index`` (classes present in the split), not by
class id; :func:`summarize_detection_metrics` maps them back to class names.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from roadvision.training.callbacks import f1_score

LATENCY_PARTS = ("preprocess", "inference", "postprocess")  # "loss" is a training-only cost


@dataclass
class EvaluationResult:
    split: str
    overall: dict[str, float]
    per_class: dict[str, dict[str, float]]
    speed_ms: dict[str, float]
    latency_ms: float
    fps: float
    save_dir: Path | None = None
    extra: dict[str, float] = field(default_factory=dict)

    def tracking_metrics(self, prefix: str = "final") -> dict[str, float]:
        base = f"{prefix}/{self.split}"
        metrics = {f"{base}/{k}": v for k, v in self.overall.items()}
        for name, values in self.per_class.items():
            for key in ("AP50", "AP50-95", "precision", "recall", "f1"):
                metrics[f"{base}/{key}/{name}"] = values[key]
        metrics[f"{prefix}/latency_ms_per_image"] = self.latency_ms
        metrics[f"{prefix}/fps"] = self.fps
        metrics.update({f"{prefix}/{k}": v for k, v in self.extra.items()})
        return metrics

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["save_dir"] = str(self.save_dir) if self.save_dir else None
        return data


def summarize_detection_metrics(metrics: Any, split: str) -> EvaluationResult:
    """Extract overall and per-class results from an Ultralytics ``DetMetrics``."""
    box = metrics.box
    names = {int(k): str(v) for k, v in metrics.names.items()}
    instances = getattr(metrics, "nt_per_class", None)

    per_class: dict[str, dict[str, float]] = {}
    for i, class_id in enumerate(box.ap_class_index):
        class_id = int(class_id)
        values = {
            "precision": float(box.p[i]),
            "recall": float(box.r[i]),
            "f1": float(box.f1[i]),
            "AP50": float(box.ap50[i]),
            "AP50-95": float(box.ap[i]),
        }
        if instances is not None and len(instances) > class_id:
            values["instances"] = float(instances[class_id])
        per_class[names.get(class_id, str(class_id))] = values

    precision, recall = float(box.mp), float(box.mr)
    f1_values = [v["f1"] for v in per_class.values()]
    overall = {
        "precision": precision,
        "recall": recall,
        "f1": sum(f1_values) / len(f1_values) if f1_values else f1_score(precision, recall),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
    }
    speed = {k: float(v) for k, v in (getattr(metrics, "speed", None) or {}).items()}
    latency = sum(speed.get(part, 0.0) for part in LATENCY_PARTS)
    save_dir = getattr(metrics, "save_dir", None)
    return EvaluationResult(
        split=split,
        overall=overall,
        per_class=per_class,
        speed_ms=speed,
        latency_ms=latency,
        fps=1000.0 / latency if latency > 0 else 0.0,
        save_dir=Path(save_dir) if save_dir else None,
    )


def evaluate_weights(
    weights: Path,
    data_yaml: Path,
    *,
    split: str,
    imgsz: int,
    batch: int,
    device: str | None,
    output_dir: Path,
    model_factory: Callable[[str], Any],
) -> EvaluationResult:
    """Validate `weights` on one split with Ultralytics and summarize the result."""
    model = model_factory(str(weights))
    kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "batch": batch,
        "plots": True,
        "save_dir": str(output_dir),
        "verbose": False,
    }
    if device:
        kwargs["device"] = device
    result = summarize_detection_metrics(model.val(**kwargs), split)
    result.extra = model_facts(weights, model)
    return result


def model_facts(weights: Path, model: Any) -> dict[str, float]:
    """Checkpoint size, parameter count and GFLOPs (at the default 640 input)."""
    facts = {"model_size_mb": weights.stat().st_size / 1e6}
    info = model.info(verbose=True)  # (layers, parameters, gradients, GFLOPs)
    if isinstance(info, tuple) and len(info) >= 4:
        facts["parameters"] = float(info[1])
        facts["gflops"] = float(info[3])
    return facts
