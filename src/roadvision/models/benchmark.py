"""``roadvision-model benchmark``: PyTorch (Ultralytics) against ONNX Runtime, measured.

Both run the same images one at a time on the same machine, end to end (image decode,
letterbox, model, NMS, boxes back to image pixels), with the same thresholds. The first
``warmup`` images are run but not timed. Reported per backend: median, 90th percentile and
mean milliseconds per image, images per second and model file size, plus how well the two
agree: the share of PyTorch's boxes that ONNX Runtime also finds (same class, IoU >= 0.9).

Agreement is not exactly 100% by design: Ultralytics feeds a PyTorch model a rectangle
padded only to a multiple of 32, while the exported model has a fixed square input, so
the two see slightly different pixels. Accuracy is compared properly with
``roadvision-train evaluate --onnx``, which scores the ONNX model on the whole split with
the same scorer as the PyTorch model.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from roadvision.models.onnx_detector import OnnxDetector
from roadvision.utils.paths import write_text_lf

# image path -> (boxes (n, 4) in image pixels, classes (n,), scores (n,))
Backend = Callable[[Path], tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Timing:
    name: str
    milliseconds: list[float]
    model_bytes: int

    def summary(self) -> dict[str, Any]:
        ms = np.array(self.milliseconds)
        return {
            "images": len(ms),
            "median_ms": round(float(np.median(ms)), 2),
            "p90_ms": round(float(np.percentile(ms, 90)), 2),
            "mean_ms": round(float(ms.mean()), 2),
            "images_per_second": round(1000.0 / float(ms.mean()), 2),
            "model_mb": round(self.model_bytes / 1e6, 2),
        }


def onnx_backend(detector: OnnxDetector, *, conf: float, iou: float, max_det: int) -> Backend:
    def run(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read {path}")
        found = detector.predict(image, conf=conf, iou=iou, max_det=max_det)
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in found], dtype=float).reshape(-1, 4)
        return (
            boxes,
            np.array([d.class_id for d in found], dtype=int),
            np.array([d.confidence for d in found]),
        )

    return run


def torch_backend(
    weights: Path, *, imgsz: int, conf: float, iou: float, max_det: int
) -> Backend:  # pragma: no cover - needs torch
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def run(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        result = model.predict(
            str(path), imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device="cpu", verbose=False
        )[0]
        b = result.boxes
        return (
            b.xyxy.cpu().numpy().astype(float),
            b.cls.cpu().numpy().astype(int),
            b.conf.cpu().numpy().astype(float),
        )

    return run


def time_backend(
    backend: Backend,
    images: Sequence[Path],
    warmup: int,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list[float], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    for path in images[:warmup]:
        backend(path)
    milliseconds, outputs = [], []
    for path in images:
        started = clock()
        outputs.append(backend(path))
        milliseconds.append((clock() - started) * 1000.0)
    return milliseconds, outputs


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def agreement(
    reference: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
    candidate: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
    threshold: float = 0.9,
) -> dict[str, Any]:
    """Share of the reference boxes the candidate also finds (same class, IoU >= threshold)."""
    total = found = 0
    for (rb, rc, _), (cb, cc, _) in zip(reference, candidate, strict=True):
        total += len(rb)
        if len(rb) and len(cb):
            ious = _iou(rb, cb)
            same = rc[:, None] == cc[None, :]
            found += int(((ious >= threshold) & same).any(axis=1).sum())
    return {
        "reference_boxes": total,
        "matched": found,
        "share": round(found / total, 4) if total else None,
        "iou_threshold": threshold,
    }


def run_benchmark(
    images: Sequence[Path],
    backends: dict[str, tuple[Backend, int]],
    *,
    warmup: int = 3,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Time each backend over the same images; agreement of the others with the first."""
    if len(images) <= warmup:
        raise ValueError(f"need more than {warmup} images, got {len(images)}")
    results: dict[str, Any] = {}
    outputs: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for name, (backend, model_bytes) in backends.items():
        milliseconds, outputs[name] = time_backend(backend, images, warmup, clock)
        results[name] = Timing(name, milliseconds, model_bytes).summary()
    names = list(backends)
    reference = names[0]
    for name in names[1:]:
        results[name]["agreement_with_" + reference] = agreement(outputs[reference], outputs[name])
        results[name]["speedup_vs_" + reference] = round(
            results[reference]["mean_ms"] / results[name]["mean_ms"], 2
        )
    return {
        "images": len(images),
        "warmup": warmup,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "backends": results,
    }


def render(report: dict[str, Any], title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"{report['images']} images, {report['warmup']} warm-up runs not timed; {report['machine']['processor']}, {report['machine']['cpu_count']} cores.",
        "",
    ]
    lines += [
        "| Backend | Median ms/image | p90 ms | Mean ms | Images/s | Model MB | Agreement |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in report["backends"].items():
        agree = next((v for k, v in r.items() if k.startswith("agreement_with_")), None)
        share = (
            f"{agree['share']:.1%} of {agree['reference_boxes']} boxes"
            if agree and agree["share"] is not None
            else "reference"
        )
        lines.append(
            f"| {name} | {r['median_ms']} | {r['p90_ms']} | {r['mean_ms']} | {r['images_per_second']} | {r['model_mb']} | {share} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], out_dir: Path, name: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / f"{name}.json", out_dir / f"{name}.md"
    write_text_lf(json_path, json.dumps(report, indent=2) + "\n")
    write_text_lf(md_path, render(report, f"Inference benchmark: {name}"))
    return json_path, md_path
