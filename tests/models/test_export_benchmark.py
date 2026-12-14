"""Export (checkpoint -> ONNX + model card) and the benchmark, with fakes for PyTorch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from roadvision.models import cli
from roadvision.models.benchmark import agreement, render, run_benchmark, write_report
from roadvision.models.export import ExportError, export_onnx, read_checkpoint

pytest.importorskip("onnxruntime")
from .tiny_onnx import write_tiny_model, yolo_output

NAMES = {0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack", 3: "pothole"}


def make_checkpoint(folder: Path, imgsz: int = 64) -> Path:
    folder.mkdir(parents=True)
    (folder / "best.pt").write_bytes(b"pretend weights")
    info = {
        "experiment": {"id": "CE2", "name": folder.name},
        "weights_sha256": hashlib.sha256(b"pretend weights").hexdigest(),
        "imgsz": imgsz,
        "classes": {str(k): v for k, v in NAMES.items()},
        "mlflow_run_id": "e8d5",
        "git_commit": "7fa956c",
        "validation": {"mAP50": 0.4768, "mAP50-95": 0.2144},
    }
    (folder / "model.json").write_text(json.dumps(info))
    return folder


def tiny_exporter(names: dict[int, str] = NAMES, size: int = 64):
    def export(weights: Path, imgsz: int, opset: int | None) -> Path:
        assert weights.read_bytes() == b"pretend weights" and imgsz == size
        output = yolo_output([(32, 32, 16, 16, [0.1, 0.0, 0.0, 0.9])])
        return write_tiny_model(weights.with_suffix(".onnx"), output, size=size, names=names)

    return export


def test_export_writes_the_model_and_a_card_that_traces_back(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path / "checkpoints" / "colab_E2")
    before = sorted(p.name for p in checkpoint.iterdir())
    result = export_onnx(checkpoint, tmp_path / "onnx" / "colab_E2", exporter=tiny_exporter())
    assert result.model.is_file() and result.card.is_file()
    card = json.loads(result.card.read_text())
    assert card["sha256"] == hashlib.sha256(result.model.read_bytes()).hexdigest()
    assert card["imgsz"] == 64 and card["classes"]["3"] == "pothole"
    assert card["input"]["shape"] == [1, 3, 64, 64] and card["output"]["shape"] == [1, 8, 1]
    assert card["opset"] == 17
    assert card["source"]["mlflow_run_id"] == "e8d5" and card["validation"]["mAP50-95"] == 0.2144
    assert sorted(p.name for p in checkpoint.iterdir()) == before, "the DVC-tracked checkpoint is untouched"  # fmt: skip


def test_export_refuses_wrong_classes_size_or_weights(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path / "ck")
    with pytest.raises(ExportError, match="exported classes"):
        export_onnx(checkpoint, tmp_path / "a", exporter=tiny_exporter(names={0: "x", 1: "y", 2: "z", 3: "w"}))  # fmt: skip
    with pytest.raises(ExportError, match="exported input size 32"):
        export_onnx(checkpoint, tmp_path / "b", exporter=_sized(32))
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    (checkpoint / "best.pt").write_bytes(b"changed")
    with pytest.raises(ExportError, match="does not match the SHA-256"):
        read_checkpoint(checkpoint)
    with pytest.raises(ExportError, match="dvc pull"):
        read_checkpoint(tmp_path / "missing")


def _sized(size: int):
    def export(weights: Path, imgsz: int, opset: int | None) -> Path:
        output = yolo_output([(8, 8, 4, 4, [0.9, 0.0, 0.0, 0.0])])
        return write_tiny_model(weights.with_suffix(".onnx"), output, size=size, names=NAMES)

    return export


def test_benchmark_times_each_backend_and_measures_agreement(tmp_path: Path) -> None:
    images = [tmp_path / f"{i}.jpg" for i in range(5)]
    ticks = iter(np.arange(0, 100, 0.01))
    box = (np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([3]), np.array([0.9]))
    moved = (np.array([[5.0, 5.0, 15.0, 15.0]]), np.array([3]), np.array([0.9]))
    calls = {"slow": 0}

    def slow(path: Path):
        calls["slow"] += 1
        next(ticks)  # each call advances the fake clock once more
        return box

    def fast(path: Path):
        return box if path.name != "4.jpg" else moved

    report = run_benchmark(images, {"pytorch": (slow, 5_000_000), "onnxruntime": (fast, 10_000_000)}, warmup=2, clock=lambda: next(ticks))  # fmt: skip
    assert calls["slow"] == 7  # 2 warm-up + 5 timed
    pytorch, onnx_rt = report["backends"]["pytorch"], report["backends"]["onnxruntime"]
    assert pytorch["median_ms"] == pytest.approx(20.0) and onnx_rt["median_ms"] == pytest.approx(10.0)  # fmt: skip
    assert onnx_rt["speedup_vs_pytorch"] == pytest.approx(2.0)
    assert onnx_rt["agreement_with_pytorch"] == {"reference_boxes": 5, "matched": 4, "share": 0.8, "iou_threshold": 0.9}  # fmt: skip
    json_path, md_path = write_report(report, tmp_path / "out", "colab_E2")
    assert json.loads(json_path.read_text())["images"] == 5
    assert "| onnxruntime | 10.0 |" in md_path.read_text() and "80.0% of 5 boxes" in render(
        report, "t"
    )
    with pytest.raises(ValueError, match="need more than 2 images"):
        run_benchmark(images[:2], {"a": (fast, 1)}, warmup=2)
    assert (
        agreement([box], [(np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0))])["share"] == 0.0
    )


def test_cli_exports_and_reports_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:  # fmt: skip
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "configs").mkdir()
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(tmp_path))
    from roadvision.utils.settings import get_settings

    get_settings.cache_clear()
    try:
        make_checkpoint(tmp_path / "models" / "checkpoints" / "colab_E2")
        monkeypatch.setattr("roadvision.models.export.ultralytics_exporter", tiny_exporter())
        monkeypatch.setattr(cli, "export_onnx", lambda c, o, opset: export_onnx(c, o, opset=opset, exporter=tiny_exporter()))  # fmt: skip
        assert cli.main(["export", "--checkpoint", "models/checkpoints/colab_E2"]) == 0
        assert (tmp_path / "models/onnx/colab_E2/model.onnx").is_file()
        assert cli.main(["export", "--checkpoint", "models/checkpoints/nope"]) == 2
        assert "dvc pull" in caplog.text
        folder = tmp_path / "imgs"
        folder.mkdir()
        for i in range(10):
            (folder / f"Japan_{i:03d}.jpg").write_bytes(b"x")
        args = cli.build_parser().parse_args(["benchmark", "--checkpoint", "c", "--images-dir", str(folder), "--images", "4"])  # fmt: skip
        picked = cli.benchmark_images(get_settings(), args)
        assert [p.name for p in picked] == ["Japan_000.jpg", "Japan_002.jpg", "Japan_004.jpg", "Japan_006.jpg"]  # fmt: skip
    finally:
        get_settings.cache_clear()
