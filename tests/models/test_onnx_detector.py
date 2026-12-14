"""OnnxDetector: letterbox, decoding, NMS and mapping back, as Ultralytics does them.

Checked here against hand-computed values and a tiny ONNX model. Against the real thing:
on YOLO11n exported by Ultralytics 8.4.213, it returned exactly Ultralytics' own ONNX
predictions (boxes, classes, scores, order) on six images of different shapes.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from roadvision.models.onnx_detector import (
    Detection,
    Letterbox,
    OnnxDetector,
    OnnxModelError,
    decode,
    letterbox,
    nms,
    read_image,
    read_metadata,
)

pytest.importorskip("onnxruntime")
from .tiny_onnx import write_tiny_model, yolo_output


def test_letterbox_keeps_the_aspect_ratio_and_centres_with_grey() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)  # wide: 200 x 100
    fitted, fit = letterbox(image, 64)
    assert fitted.shape == (64, 64, 3)
    assert fit == Letterbox(gain_x=32 / 100, gain_y=32 / 100, pad_x=0, pad_y=16, width=200, height=100)  # fmt: skip
    assert (fitted[:16] == 114).all() and (fitted[48:] == 114).all() and (fitted[16:48] == 0).all()
    tall = np.zeros((300, 100, 3), dtype=np.uint8)
    _, fit = letterbox(tall, 64)
    assert (fit.pad_x, fit.pad_y) == (21, 0) and fit.gain_x == pytest.approx(21 / 100)


def test_nms_keeps_the_best_of_overlapping_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], dtype=float)
    assert list(nms(boxes, np.array([0.5, 0.9, 0.7]), 0.5)) == [1, 2]
    assert list(nms(boxes, np.array([0.5, 0.9, 0.7]), 0.99)) == [1, 2, 0]


def test_decode_filters_suppresses_per_class_and_maps_back() -> None:
    fit = Letterbox(gain_x=0.5, gain_y=0.5, pad_x=0, pad_y=16, width=128, height=64)
    output = yolo_output([
        (16, 32, 8, 8, [0.9, 0.1]),   # class 0
        (17, 32, 8, 8, [0.8, 0.0]),   # same place, same class: suppressed
        (17, 32, 8, 8, [0.0, 0.85]),  # same place, other class: kept
        (40, 40, 4, 4, [0.2, 0.1]),   # under the threshold
    ])  # fmt: skip
    boxes, classes, scores = decode(output, fit, conf=0.25, iou=0.5, max_det=300)
    assert list(classes) == [0, 1] and list(scores) == pytest.approx([0.9, 0.85])
    # (cx 16, cy 32, 8x8) in input pixels -> minus the padding, divided by the gain
    assert boxes[0] == pytest.approx([24, 24, 40, 40])
    one, *_ = decode(output, fit, conf=0.25, iou=0.5, max_det=1)
    assert len(one) == 1
    none = decode(output, fit, conf=0.95, iou=0.5, max_det=300)
    assert none[0].shape == (0, 4)


def test_boxes_are_clipped_to_the_image() -> None:
    fit = Letterbox(1.0, 1.0, 0, 0, 50, 50)
    boxes, _, _ = decode(yolo_output([(48, 2, 10, 10, [0.9])]), fit, conf=0.1, iou=0.5, max_det=5)
    assert boxes[0] == pytest.approx([43, 0, 50, 7])


def test_metadata_gives_names_and_size() -> None:
    names, size = read_metadata({"names": "{0: 'D00', 1: 'D10'}", "imgsz": "[640, 640]"})
    assert names == {0: "D00", 1: "D10"} and size == 640
    assert read_metadata({}) == ({}, None)


def test_a_real_onnx_file_runs_end_to_end(tmp_path: Path) -> None:
    output = yolo_output([(32, 32, 16, 16, [0.1, 0.9]), (10, 10, 4, 4, [0.05, 0.02])])
    model = write_tiny_model(tmp_path / "tiny.onnx", output, size=64, names={0: "crack", 1: "pothole"})  # fmt: skip
    detector = OnnxDetector.load(model)
    assert detector.imgsz == 64 and detector.names == {0: "crack", 1: "pothole"}
    image = np.zeros((64, 128, 3), dtype=np.uint8)  # 2:1, so the input is padded top and bottom
    (found,) = detector.predict(image, conf=0.25)
    assert found == Detection(48.0, 16.0, 80.0, 48.0, 1, "pothole", pytest.approx(0.9))
    assert found.as_dict() == {"box": [48.0, 16.0, 80.0, 48.0], "class_id": 1, "class_name": "pothole", "confidence": 0.9}  # fmt: skip
    with pytest.raises(ValueError, match="HxWx3"):
        detector.predict(np.zeros((10, 10), dtype=np.uint8))


def test_unreadable_models_and_images_are_reported(tmp_path: Path) -> None:
    with pytest.raises(OnnxModelError, match="no ONNX model"):
        OnnxDetector.load(tmp_path / "missing.onnx")
    (tmp_path / "bad.onnx").write_bytes(b"not a model")
    with pytest.raises(OnnxModelError, match="not a readable ONNX model"):
        OnnxDetector.load(tmp_path / "bad.onnx")
    with pytest.raises(ValueError, match="not a readable image"):
        read_image(b"hello")
    ok, png = cv2.imencode(".png", np.full((5, 7, 3), 200, dtype=np.uint8))
    assert ok and read_image(png.tobytes()).shape == (5, 7, 3)
