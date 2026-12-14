"""A tiny YOLO-shaped ONNX model for tests: its output is a fixed array, whatever the input.

It has what OnnxDetector needs from a real export: one input ``images`` (1x3xSxS), one
output ``(1, 4 + classes, anchors)`` and Ultralytics' ``names`` / ``imgsz`` metadata.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def write_tiny_model(
    path: Path, output: np.ndarray, *, size: int = 64, names: dict[int, str] | None = None
) -> Path:
    names = names or {i: f"class{i}" for i in range(output.shape[1] - 4)}
    constant = numpy_helper.from_array(output.astype(np.float32), name="fixed")
    # output = fixed + 0 * mean(images): the input is used, so ONNX Runtime keeps it.
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
        helper.make_node("Mul", ["mean", "zero"], ["nothing"]),
        helper.make_node("Add", ["fixed", "nothing"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny-yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(output.shape))],
        initializer=[constant, numpy_helper.from_array(np.array(0, dtype=np.float32), name="zero")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for key, value in {"names": str(names), "imgsz": str([size, size]), "task": "detect"}.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def yolo_output(anchors: list[tuple[float, float, float, float, list[float]]]) -> np.ndarray:
    """(cx, cy, w, h, [class scores]) per anchor -> a (1, 4 + nc, anchors) array."""
    rows = [[cx, cy, w, h, *scores] for cx, cy, w, h, scores in anchors]
    return np.array(rows, dtype=np.float32).T[None]
