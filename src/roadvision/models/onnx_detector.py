"""YOLO11 inference with ONNX Runtime and NumPy only: no PyTorch, no Ultralytics.

This is what the inference service runs. It reproduces Ultralytics' own pipeline for an
exported detection model with a fixed square input:

* letterbox: scale the image to fit ``imgsz`` keeping its aspect ratio (OpenCV, bilinear),
  pad the rest with grey 114 split evenly on both sides, BGR -> RGB, scale to 0..1;
* the model returns ``(1, 4 + classes, anchors)``: box centre, width and height in input
  pixels, then one score per class;
* each anchor keeps its best class; anchors under ``conf`` are dropped; boxes of the same
  class overlapping more than ``iou`` are suppressed (greedy NMS, highest score first);
  at most ``max_det`` boxes are kept;
* boxes are mapped back to the original image (padding removed, scale undone, clipped).

The class names and input size come from the metadata Ultralytics writes into the ONNX
file, so one ``.onnx`` file is enough to serve a model.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

LETTERBOX_COLOUR = (114, 114, 114)


class OnnxModelError(RuntimeError):
    """The ONNX file is missing, unreadable or not a YOLO detection model."""


@dataclass(frozen=True)
class Detection:
    """One detected object, in the pixels of the original image."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "box": [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)],
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
        }


class Session(Protocol):
    """The part of ``onnxruntime.InferenceSession`` used here (tests pass a fake)."""

    def get_inputs(self) -> Sequence[Any]: ...

    def get_outputs(self) -> Sequence[Any]: ...

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]: ...


@dataclass(frozen=True)
class Letterbox:
    """How an image was fitted into the square input (to map boxes back)."""

    gain_x: float
    gain_y: float
    pad_x: int
    pad_y: int
    width: int
    height: int


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """Ultralytics ``LetterBox(auto=False, scaleup=True, center=True)`` for a square input."""
    height, width = image.shape[:2]
    gain = min(size / height, size / width)
    new_w, new_h = max(round(width * gain), 1), max(round(height * gain), 1)
    if (new_w, new_h) != (width, height):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=LETTERBOX_COLOUR
    )
    # Boxes go back with each side's own gain (the rounded size) and these pads, as in
    # Ultralytics' scale_boxes.
    return image, Letterbox(new_w / width, new_h / height, left, top, width, height)


def to_tensor(image_bgr: np.ndarray) -> np.ndarray:
    """HWC BGR uint8 -> 1x3xHxW RGB float32 in 0..1."""
    rgb = image_bgr[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(rgb, dtype=np.float32)[None] / 255.0


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Indices kept by greedy non-maximum suppression, highest score first."""
    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        xx1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        overlap = inter / (areas[best] + areas[rest] - inter + 1e-9)
        order = rest[overlap <= iou]
    return np.array(keep, dtype=int)


def decode(
    output: np.ndarray,
    fit: Letterbox,
    *,
    conf: float,
    iou: float,
    max_det: int,
    max_nms: int = 30000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(1, 4 + nc, anchors)`` -> boxes (n, 4) in original pixels, classes (n,), scores (n,)."""
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] < 5:
        raise OnnxModelError(f"expected a (1, 4 + classes, anchors) output, got {output.shape}")
    predictions = output[0].T  # (anchors, 4 + nc)
    class_scores = predictions[:, 4:]
    classes = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(classes)), classes]
    mask = scores > conf
    if not mask.any():
        return np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0)
    xywh, classes, scores = predictions[mask, :4], classes[mask], scores[mask]
    if len(scores) > max_nms:  # as Ultralytics: only the best candidates go to NMS
        best = np.argsort(-scores, kind="stable")[:max_nms]
        xywh, classes, scores = xywh[best], classes[best], scores[best]
    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    offset = classes[:, None].astype(boxes.dtype) * 7680.0  # one class never suppresses another
    keep = nms(boxes + offset, scores, iou)[:max_det]
    boxes, classes, scores = boxes[keep], classes[keep], scores[keep]
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - fit.pad_x) / fit.gain_x
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - fit.pad_y) / fit.gain_y
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, fit.width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, fit.height)
    return boxes.astype(float), classes.astype(int), scores.astype(float)


def read_metadata(metadata: dict[str, str]) -> tuple[dict[int, str], int | None]:
    """Class names and input size from the metadata Ultralytics stores in the ONNX file."""
    names: dict[int, str] = {}
    if "names" in metadata:
        parsed = ast.literal_eval(metadata["names"])
        names = {int(k): str(v) for k, v in parsed.items()}
    imgsz = None
    if "imgsz" in metadata:
        size = ast.literal_eval(metadata["imgsz"])
        imgsz = int(size[0]) if isinstance(size, (list, tuple)) else int(size)
    return names, imgsz


class OnnxDetector:
    """A YOLO detection model exported to ONNX, run with ONNX Runtime on the CPU."""

    def __init__(
        self,
        session: Session,
        *,
        names: dict[int, str] | None = None,
        imgsz: int | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        meta_names, meta_imgsz = read_metadata(metadata or {})
        self.session = session
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise OnnxModelError(f"expected one input, the model has {len(inputs)}")
        self.input_name = inputs[0].name
        shape = list(inputs[0].shape)
        fixed = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        size = imgsz or meta_imgsz or fixed
        if size is None:
            raise OnnxModelError("input size unknown: pass imgsz (the model has a dynamic input)")
        self.imgsz = int(size)
        self.names = names or meta_names
        self.metadata = dict(metadata or {})

    @classmethod
    def load(
        cls, path: Path, *, providers: Sequence[str] = ("CPUExecutionProvider",), threads: int = 0
    ) -> OnnxDetector:
        if not Path(path).is_file():
            raise OnnxModelError(f"no ONNX model at {path}")
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        try:
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=list(providers)
            )
        except Exception as exc:  # onnxruntime raises its own exception types
            raise OnnxModelError(f"{path} is not a readable ONNX model: {exc}") from exc
        metadata = dict(session.get_modelmeta().custom_metadata_map)
        return cls(session, metadata=metadata)

    def raw(self, image_bgr: np.ndarray) -> tuple[np.ndarray, Letterbox]:
        fitted, fit = letterbox(image_bgr, self.imgsz)
        (output,) = self.session.run(None, {self.input_name: to_tensor(fitted)})[:1]
        return output, fit

    def predict(
        self, image_bgr: np.ndarray, *, conf: float = 0.25, iou: float = 0.7, max_det: int = 300
    ) -> list[Detection]:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 BGR image, got shape {image_bgr.shape}")
        output, fit = self.raw(image_bgr)
        boxes, classes, scores = decode(output, fit, conf=conf, iou=iou, max_det=max_det)
        return [
            Detection(*map(float, box), int(c), self.names.get(int(c), str(int(c))), float(s))
            for box, c, s in zip(boxes, classes, scores, strict=True)
        ]


def read_image(data: bytes) -> np.ndarray:
    """Encoded image bytes (JPEG, PNG, ...) -> BGR array; ValueError if undecodable."""
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR) if array.size else None
    if image is None:
        raise ValueError("not a readable image (JPEG, PNG, BMP or WebP expected)")
    return image


def onnx_predictor(
    detector: OnnxDetector, *, conf: float = 0.001, iou: float = 0.7, max_det: int = 300
) -> Any:
    """A predictor for ``roadvision-train evaluate --onnx``: Ultralytics' validation settings."""
    from roadvision.training.predict import Prediction

    def predict(paths: Sequence[Path]) -> Any:
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot read {path}")
            output, fit = detector.raw(image)
            boxes, classes, scores = decode(output, fit, conf=conf, iou=iou, max_det=max_det)
            yield Prediction(boxes, classes, scores, fit.width, fit.height)

    return predict
