"""``roadvision-model export``: a versioned checkpoint -> ONNX model + model card.

The input is a folder made by ``roadvision-train checkpoint`` and versioned with DVC
(``models/checkpoints/<experiment>/``: ``best.pt`` + ``model.json``), so the exported model
traces back to one MLflow run, one commit and one dataset version. The output goes to
``models/onnx/<experiment>/``, to be versioned with DVC as well:

* ``model.onnx``: fixed 1x3xSxS input (S = the training ``imgsz``), output
  ``(1, 4 + classes, anchors)`` without NMS; Ultralytics stores the class names and the
  input size in its metadata, which is all :class:`~.onnx_detector.OnnxDetector` needs;
* ``model_card.json``: where it comes from (checkpoint SHA-256, run, commit, dataset),
  how it was exported (opset, package versions), its classes, input and output, its
  SHA-256, and the checkpoint's validation metrics.

The export is checked before anything is written: the file must load in ONNX Runtime,
declare the checkpoint's classes and return the expected output shape.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np

from roadvision.models.onnx_detector import OnnxDetector, OnnxModelError
from roadvision.utils.paths import write_text_lf

ONNX_DIR = Path("models") / "onnx"
MODEL_NAME = "model.onnx"
CARD_NAME = "model_card.json"

# (weights, imgsz, opset or None) -> path of the exported .onnx file
Exporter = Callable[[Path, int, int | None], Path]


class ExportError(RuntimeError):
    """The checkpoint cannot be exported, or the export failed its checks."""


@dataclass(frozen=True)
class ExportResult:
    model: Path
    card: Path
    info: dict[str, Any]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return None


def ultralytics_exporter(
    weights: Path, imgsz: int, opset: int | None
) -> Path:  # pragma: no cover - needs torch
    from ultralytics import YOLO

    exported = YOLO(str(weights)).export(
        format="onnx", imgsz=imgsz, opset=opset, simplify=True, dynamic=False, half=False, nms=False
    )
    return Path(str(exported))


def read_checkpoint(checkpoint: Path) -> dict[str, Any]:
    """``model.json`` of a checkpoint folder, after checking ``best.pt`` against it."""
    weights, card = checkpoint / "best.pt", checkpoint / "model.json"
    if not weights.is_file() or not card.is_file():
        raise ExportError(
            f"{checkpoint} is not a checkpoint folder (best.pt + model.json). Get it with "
            f"`dvc pull {checkpoint.as_posix()}.dvc`, or make it with `roadvision-train checkpoint`."
        )
    info = json.loads(card.read_text(encoding="utf-8"))
    recorded = info.get("weights_sha256")
    if recorded and recorded != sha256(weights):
        raise ExportError(f"{weights} does not match the SHA-256 in model.json: re-run `dvc pull`")
    return info


def export_onnx(
    checkpoint: Path,
    out_dir: Path,
    *,
    opset: int | None = None,
    exporter: Exporter = ultralytics_exporter,
    load: Callable[[Path], OnnxDetector] = OnnxDetector.load,
) -> ExportResult:
    checkpoint_info = read_checkpoint(checkpoint)
    imgsz = int(checkpoint_info["imgsz"])
    classes = checkpoint_info.get("classes") or {}
    expected = {
        int(k): str(v)
        for k, v in (classes.items() if isinstance(classes, dict) else enumerate(classes))
    }

    with tempfile.TemporaryDirectory() as scratch:
        # Export from a copy: Ultralytics writes best.onnx next to the weights, and the
        # checkpoint folder is a DVC output that must stay untouched.
        weights = Path(scratch) / "best.pt"
        shutil.copyfile(checkpoint / "best.pt", weights)
        exported = exporter(weights, imgsz, opset)
        if not exported.is_file():
            raise ExportError(f"the exporter did not produce {exported}")
        try:
            detector = load(exported)
        except OnnxModelError as exc:
            raise ExportError(str(exc)) from exc
        if detector.imgsz != imgsz:
            raise ExportError(
                f"exported input size {detector.imgsz}, the model was trained at {imgsz}"
            )
        if expected and detector.names != expected:
            raise ExportError(f"exported classes {detector.names}, the checkpoint has {expected}")
        output, _ = detector.raw(np.full((imgsz, imgsz, 3), 114, dtype=np.uint8))
        if output.shape[:2] != (1, 4 + len(detector.names)):
            raise ExportError(
                f"output shape {output.shape}, expected (1, {4 + len(detector.names)}, anchors)"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        model = out_dir / MODEL_NAME
        shutil.copyfile(exported, model)

    if opset is None:  # the opset Ultralytics chose, if the onnx package is here to read it
        try:
            import onnx

            proto = onnx.load(str(model), load_external_data=False)
            opset = max(o.version for o in proto.opset_import if o.domain in ("", "ai.onnx"))
        except ImportError:
            pass
    session_input = detector.session.get_inputs()[0]
    info: dict[str, Any] = {
        "experiment": checkpoint_info.get("experiment"),
        "format": "onnx",
        "file": MODEL_NAME,
        "sha256": sha256(model),
        "bytes": model.stat().st_size,
        "imgsz": imgsz,
        "classes": {str(k): v for k, v in sorted(detector.names.items())},
        "input": {
            "name": session_input.name,
            "shape": list(session_input.shape),
            "dtype": "float32",
            "layout": "1x3xHxW RGB 0..1, letterboxed with grey 114",
        },
        "output": {
            "shape": list(output.shape),
            "layout": "(1, 4 + classes, anchors): cx, cy, w, h in input pixels, then class scores; no NMS",
        },
        "opset": opset,
        "source": {
            "checkpoint": checkpoint.as_posix(),
            "weights_sha256": checkpoint_info.get("weights_sha256"),
            "mlflow_run_id": checkpoint_info.get("mlflow_run_id"),
            "git_commit": checkpoint_info.get("git_commit"),
            "config_file": checkpoint_info.get("config_file"),
            "dataset": checkpoint_info.get("dataset"),
            "best_epoch": checkpoint_info.get("best_epoch"),
        },
        "validation": checkpoint_info.get("validation"),
        "whole_image": checkpoint_info.get("whole_image"),
        "exported_with": {p: _version(p) for p in ("ultralytics", "torch", "onnx", "onnxruntime")},
    }
    card = out_dir / CARD_NAME
    write_text_lf(card, json.dumps(info, indent=2) + "\n")
    return ExportResult(model, card, info)
