from __future__ import annotations

from pathlib import Path

import pytest

from roadvision.training.evaluate import evaluate_weights, model_facts, summarize_detection_metrics

from .fakes import FakeDetMetrics, World


def test_per_class_values_are_mapped_through_ap_class_index() -> None:
    result = summarize_detection_metrics(FakeDetMetrics(None), "val")

    assert list(result.per_class) == ["D00", "D20", "D40"]  # D10 has no instances
    assert result.per_class["D20"] == {
        "precision": 0.60,
        "recall": 0.50,
        "f1": 0.545,
        "AP50": 0.40,
        "AP50-95": 0.20,
        "instances": 4.0,
    }
    assert {name: v["AP50"] for name, v in result.per_class.items()} == {
        "D00": 0.30,
        "D20": 0.40,
        "D40": 0.50,
    }
    assert {name: v["AP50-95"] for name, v in result.per_class.items()} == {
        "D00": 0.10,
        "D20": 0.20,
        "D40": 0.30,
    }
    assert result.per_class["D40"]["instances"] == 2.0


def test_overall_metrics_and_speed() -> None:
    result = summarize_detection_metrics(FakeDetMetrics(Path("out")), "test")

    assert result.overall == {
        "precision": 0.60,
        "recall": 0.50,
        "f1": pytest.approx((0.444 + 0.545 + 0.646) / 3),
        "mAP50": 0.40,
        "mAP50-95": 0.20,
    }
    assert result.latency_ms == 10.0  # preprocess + inference + postprocess, not loss
    assert result.fps == 100.0
    assert result.save_dir == Path("out")
    assert result.split == "test"


def test_empty_split_falls_back_to_overall_f1_and_zero_fps() -> None:
    metrics = FakeDetMetrics(None)
    metrics.box.ap_class_index = []
    metrics.speed = {}
    result = summarize_detection_metrics(metrics, "val")
    assert result.per_class == {}
    assert result.overall["f1"] == pytest.approx(2 * 0.6 * 0.5 / 1.1)
    assert result.fps == 0.0


def test_tracking_metric_names() -> None:
    result = summarize_detection_metrics(FakeDetMetrics(None), "val")
    result.extra = {"gflops": 6.5}
    metrics = result.tracking_metrics()

    assert metrics["final/val/mAP50-95"] == 0.20
    assert metrics["final/val/AP50-95/D40"] == 0.30
    assert metrics["final/val/recall/D00"] == 0.40
    assert metrics["final/latency_ms_per_image"] == 10.0
    assert metrics["final/fps"] == 100.0
    assert metrics["final/gflops"] == 6.5
    assert not any("instances" in key for key in metrics)
    assert result.to_dict()["save_dir"] is None


def test_evaluate_weights_runs_ultralytics_validation(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x" * 2_000_000)
    world = World()

    result = evaluate_weights(
        weights,
        tmp_path / "data.yaml",
        split="test",
        imgsz=640,
        batch=16,
        device=None,
        output_dir=tmp_path / "eval",
        model_factory=world.factory,
    )

    (call,) = world.val_calls
    assert call == {
        "data": str(tmp_path / "data.yaml"),
        "split": "test",
        "imgsz": 640,
        "batch": 16,
        "plots": True,
        "save_dir": str(tmp_path / "eval"),
        "verbose": False,
        "weights": str(weights),
    }  # no device: Ultralytics picks one
    assert result.extra == {"model_size_mb": 2.0, "parameters": 2_600_000.0, "gflops": 6.5}
    assert (tmp_path / "eval" / "confusion_matrix.png").is_file()

    evaluate_weights(weights, tmp_path / "d.yaml", split="val", imgsz=320, batch=1, device="cpu",
                     output_dir=tmp_path / "e2", model_factory=world.factory)  # fmt: skip
    assert world.val_calls[1]["device"] == "cpu"


def test_model_facts_without_model_info(tmp_path: Path) -> None:
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x" * 500_000)

    class Silent:
        def info(self, verbose: bool = True) -> None:
            return None

    assert model_facts(weights, Silent()) == {"model_size_mb": 0.5}
