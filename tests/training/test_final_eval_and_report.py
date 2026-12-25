"""Whole-image evaluation (with sliced inference) and the experiment report."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from roadvision.training import cli
from roadvision.training.final_eval import EvaluationError, evaluate_experiment
from roadvision.training.predict import Prediction, TileWindow, merge_tiles, sliced_prediction
from roadvision.training.report import PENDING, ReportError, resolve, write_report
from roadvision.utils.settings import get_settings

from .builders import REPO_ROOT, write_train_config
from .conftest import Harness
from .test_balancing_and_tiles import build_fake_tiles


# --------------------------------------------------------------------------- merging
def test_partial_detections_of_one_object_across_tiles_merge_into_one_box() -> None:
    boxes = np.array([[90.0, 10, 100, 30], [100.0, 10, 140, 30], [300.0, 300, 320, 320]])
    classes = np.array([0, 0, 0])
    scores = np.array([0.6, 0.9, 0.8])
    tiles = np.array([0, 1, 1])
    merged, _, _ = merge_tiles(boxes, classes, scores, tiles, 0.5)
    # 90-100 and 100-140 only touch: IoS 0 -> kept apart; a real overlap merges:
    assert len(merged) == 3
    overlapping = np.array([[90.0, 10, 120, 30], [100.0, 10, 140, 30]])
    merged, _, merged_scores = merge_tiles(overlapping, np.array([0, 0]), np.array([0.6, 0.9]), np.array([0, 1]), 0.5)  # fmt: skip
    assert merged.tolist() == [[90.0, 10, 140, 30]] and merged_scores.tolist() == [0.9]


def test_merging_never_joins_classes_or_boxes_from_the_same_tile() -> None:
    boxes = np.array([[0.0, 0, 50, 50], [10.0, 10, 40, 40], [10.0, 10, 40, 40]])
    merged, _, _ = merge_tiles(boxes, np.array([0, 0, 1]), np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1]), 0.5)  # fmt: skip
    assert len(merged) == 3  # same tile (Ultralytics NMS already ran there) / other class


def test_sliced_prediction_maps_tiles_back_to_the_image() -> None:
    windows = [TileWindow(Path("a"), 0, 0), TileWindow(Path("b"), 60, 0)]
    left = Prediction(np.array([[50.0, 20, 100, 40]]), np.array([2]), np.array([0.7]), 100, 100)
    right = Prediction(np.array([[0.0, 20, 40, 40]]), np.array([2]), np.array([0.9]), 100, 100)
    boxes, classes, scores = sliced_prediction(windows, [left, right], (160, 100))
    assert boxes[0].tolist() == pytest.approx([50 / 160, 0.2, 100 / 160, 0.4])
    assert classes.tolist() == [2] and scores.tolist() == [0.9]


# --------------------------------------------------------------------------- evaluation
def oracle(dataset_root: Path, tiles_root: Path | None = None, shift: float = 0.0):  # type: ignore[no-untyped-def]
    """A predictor that 'detects' the ground truth: whole images, or tiles of the source."""

    def labels(stem: str) -> list[list[float]]:
        path = next(dataset_root.glob(f"labels/*/{stem}.txt"))
        return [list(map(float, line.split())) for line in path.read_text().splitlines() if line]

    def factory(weights: Path, config: object):  # type: ignore[no-untyped-def]
        def predict(paths: Sequence[Path]) -> Iterator[Prediction]:
            for path in paths:
                if "__x" in path.stem:
                    stem, window = path.stem.split("__x")
                    x0 = int(window.split("_")[0])
                    size, tw, th = 48, 40, 48  # build_fake_tiles: 96 px images at scale 0.5
                    rows = []
                    for c, cx, cy, w, h in labels(stem):
                        bx0, bx1 = (cx - w / 2) * size - x0, (cx + w / 2) * size - x0
                        by0, by1 = (cy - h / 2) * size, (cy + h / 2) * size
                        if min(bx1, tw) - max(bx0, 0) > 1:
                            rows.append((c, max(bx0, 0), by0, min(bx1, tw), by1))
                    width, height = tw, th
                else:
                    stem = path.stem
                    width = height = 96
                    rows = [(c, (cx - w / 2 + shift) * 96, (cy - h / 2) * 96, (cx + w / 2 + shift) * 96, (cy + h / 2) * 96) for c, cx, cy, w, h in labels(stem)]  # fmt: skip
                xyxy = np.array([r[1:] for r in rows]).reshape(-1, 4)
                yield Prediction(xyxy, np.array([int(r[0]) for r in rows]), np.full(len(rows), 0.9), width, height)  # fmt: skip

        return predict

    return factory


def test_evaluation_needs_a_trained_experiment(harness: Harness) -> None:
    with pytest.raises(EvaluationError, match="train it first"):
        evaluate_experiment(harness.config, harness.settings(), predictor_factory=oracle(harness.project.dataset_root), tracker_factory=harness.store.open)  # fmt: skip


def test_perfect_predictions_score_one_and_are_logged(harness: Harness) -> None:
    harness.run()
    outcome = evaluate_experiment(harness.config, harness.settings(), predictor_factory=oracle(harness.project.dataset_root), tracker_factory=harness.store.open)  # fmt: skip
    report = outcome.report
    assert report["mAP50"] == pytest.approx(1.0) and report["mAP50-95"] == pytest.approx(1.0)
    assert report["images"] == 6 and report["sliced_images"] == 0
    assert set(report["per_class"]) == {"D00", "D10", "D20", "D40"}
    assert report["countries"]["Czech"]["mAP50"] == pytest.approx(1.0)
    assert report["best_epoch"] == 2
    (run,) = harness.store.runs.values()
    assert run.last("coco/val/mAP50-95") == pytest.approx(1.0)
    assert "evaluation/coco_val/metrics.json" in run.artifacts
    shifted = evaluate_experiment(harness.config, harness.settings(), predictor_factory=oracle(harness.project.dataset_root, shift=0.15), tracker_factory=harness.store.open, overwrite=True)  # fmt: skip
    assert shifted.report["mAP50-95"] < 0.5


def test_tiled_images_are_scored_by_sliced_inference_on_the_whole_image(harness: Harness) -> None:
    tiles = build_fake_tiles(harness, {"Czech_000013": 2, "Czech_000014": 2})
    harness.config = write_train_config(harness.project, data={"tiles": "data/processed/rdd2022_tiles1024"})  # fmt: skip
    harness.run()
    # the fake tiles: x0 = 0 and 8, 40 px wide, of a 48 px scaled image -> full coverage
    outcome = evaluate_experiment(harness.config, harness.settings(), predictor_factory=oracle(harness.project.dataset_root, tiles), tracker_factory=harness.store.open)  # fmt: skip
    report = outcome.report
    assert report["sliced_images"] == 2 and report["tiles_predicted"] == 4
    assert report["whole_images"] == 4
    assert report["mAP50"] == pytest.approx(1.0), "tile parts merge back into whole boxes"


# --------------------------------------------------------------------------- report
@pytest.fixture
def project_with_configs(harness: Harness) -> Harness:
    for path in (REPO_ROOT / "configs" / "train").glob("*.yaml"):
        shutil.copyfile(path, harness.project.root / "configs" / "train" / path.name)
    return harness


def fake_result(harness: Harness, name: str, map5095: float, *, whole: float | None = None, latency: float = 10.0) -> None:  # fmt: skip
    run_dir = harness.project.runs / name
    run_dir.mkdir(parents=True)
    (run_dir / "roadvision_run.json").write_text(
        json.dumps({"status": "finished", "epochs_done": 40})
    )
    per_class = {"D00": {"AP50": 0.5, "AP50-95": 0.2, "precision": 0.6, "recall": 0.5, "instances": 10.0}}  # fmt: skip
    metrics = {
        "overall": {"mAP50": map5095 * 2, "mAP50-95": map5095, "precision": 0.5, "recall": 0.4},
        "per_class": per_class,
        "latency_ms": latency,
        "training": {
            "epochs_trained": 40,
            "best_epoch": 30,
            "stopping_reason": "early_stopping",
            "train_seconds": 7200.0,
            "gpu_mem_peak_gb": 2.5,
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics))
    if whole is not None:
        (run_dir / "coco_val").mkdir()
        coco = {
            "mAP50": whole * 2,
            "mAP50-95": whole,
            "latency_ms_per_image": latency,
            "per_class": {
                "D00": {
                    "AP50": 0.4,
                    "AP50-95": whole,
                    "precision": 0.5,
                    "recall": 0.5,
                    "objects": 10.0,
                }
            },
            "sizes": {b: {"mAP50-95": whole} for b in ("small", "medium", "large")},
            "countries": {"Norway": {"mAP50-95": whole / 2}},
        }
        (run_dir / "coco_val" / "metrics.json").write_text(json.dumps(coco))


def test_report_without_results_is_all_pending(project_with_configs: Harness) -> None:
    text, summary = write_report(project_with_configs.settings(), "val", None)
    assert summary["best"]["quality"] is None
    table = [line for line in text.splitlines() if re.match(r"^\| (E\d|A1)", line)]
    assert len(table) >= 8
    for line in table[:8]:
        cells = line.split("|")[7:11]  # the four mAP columns
        assert all(cell.strip() == PENDING for cell in cells), line
    assert "model chosen after E1/E2" in text


def test_report_ranks_comparable_results_and_resolves_the_winner(project_with_configs: Harness) -> None:  # fmt: skip
    h = project_with_configs
    settings = h.settings()
    fake_result(h, "E1_yolo11n_640_rfs", 0.20, latency=8.0)
    fake_result(h, "E2_yolo11s_640_rfs", 0.23, latency=15.0)
    assert resolve("E3", settings) == "E3_yolo11s_960_rfs"
    assert resolve("e4", settings) == "E4_yolo11s_tiles1024_rfs"
    assert resolve("E3", settings, size="n") == "E3_yolo11n_960_rfs"
    fake_result(h, "E4_yolo11s_tiles1024_rfs", 0.40)  # tile-level numbers: not comparable
    text, summary = write_report(settings, "val", h.project.root / "reports" / "experiments")
    assert summary["best"]["quality"]["experiment"] == "E2", "E4's tile validation is excluded"
    assert "(tiles)" in text
    assert (h.project.root / "reports" / "experiments" / "README.md").is_file()
    # once whole-image results exist, only those are ranked, and cost picks the cheap one
    fake_result(h, "E3_yolo11s_960_rfs", 0.30, whole=0.262, latency=30.0)
    shutil.rmtree(h.project.runs / "E1_yolo11n_640_rfs")
    fake_result(h, "E1_yolo11n_640_rfs", 0.20, whole=0.255, latency=8.0)
    _, summary = write_report(settings, "val", None, tolerance=0.01)
    assert summary["best"]["quality"]["experiment"] == "E3"
    assert summary["best"]["cost"]["experiment"] == "E1"


def test_unresolvable_experiments_fail_clearly(project_with_configs: Harness) -> None:
    with pytest.raises(ReportError, match="E1 and E2 must both be finished"):
        resolve("E3", project_with_configs.settings())
    with pytest.raises(ReportError, match="unknown experiment"):
        resolve("E9", project_with_configs.settings())


def test_report_cli(project_with_configs: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(project_with_configs.project.root))
    get_settings.cache_clear()
    try:
        assert cli.main(["report", "--out", "reports/experiments"]) == 0
    finally:
        get_settings.cache_clear()
    assert "RoadVision experiment comparison" in capsys.readouterr().out


def test_an_onnx_export_is_scored_beside_best_pt_not_over_it(harness: Harness) -> None:
    harness.run()
    factory = oracle(harness.project.dataset_root)
    evaluate_experiment(harness.config, harness.settings(), predictor_factory=factory, tracker_factory=harness.store.open)  # fmt: skip
    onnx = evaluate_experiment(harness.config, harness.settings(), predictor_factory=factory, tracker_factory=harness.store.open, variant="onnx")  # fmt: skip
    run_dir = onnx.metrics_file.parents[1]
    assert onnx.metrics_file.parent.name == "coco_val_onnx"
    assert (run_dir / "coco_val" / "metrics.json").is_file(), "the PyTorch scores stay"
    assert onnx.report["variant"] == "onnx"
    (run,) = harness.store.runs.values()
    assert run.last("coco_onnx/val/mAP50-95") == pytest.approx(1.0)
    assert run.last("coco/val/mAP50-95") == pytest.approx(1.0)
    assert "evaluation/coco_val_onnx/metrics.json" in run.artifacts
    from roadvision.training.cli import build_parser

    args = build_parser().parse_args(["evaluate", "--config", "c.yaml", "--onnx", "models/onnx/x/model.onnx"])  # fmt: skip
    assert args.onnx == "models/onnx/x/model.onnx"


def test_recorded_results_are_never_replaced_silently(harness: Harness) -> None:
    harness.run()
    perfect = oracle(harness.project.dataset_root)
    first = evaluate_experiment(harness.config, harness.settings(), predictor_factory=perfect, tracker_factory=harness.store.open)  # fmt: skip
    recorded = first.metrics_file.read_bytes()

    def never(weights: Path, config: object):  # type: ignore[no-untyped-def]
        raise AssertionError("nothing may be predicted when the result would be refused")

    with pytest.raises(EvaluationError, match="already exists and is kept"):
        evaluate_experiment(harness.config, harness.settings(), predictor_factory=never, tracker_factory=harness.store.open)  # fmt: skip
    assert first.metrics_file.read_bytes() == recorded


def test_a_label_scores_beside_the_record_and_can_leave_mlflow_alone(harness: Harness) -> None:
    harness.run()
    perfect = oracle(harness.project.dataset_root)
    first = evaluate_experiment(harness.config, harness.settings(), predictor_factory=perfect, tracker_factory=harness.store.open)  # fmt: skip
    recorded = first.metrics_file.read_bytes()
    (run,) = harness.store.runs.values()
    keys_before = set(run.metrics)

    again = evaluate_experiment(harness.config, harness.settings(), predictor_factory=oracle(harness.project.dataset_root, shift=0.15), tracker_factory=harness.store.open, label="cmp", track=False, save_predictions=True)  # fmt: skip
    assert again.metrics_file.parent.name == "coco_val_cmp"
    assert (again.metrics_file.parent / "predictions.csv.gz").is_file()
    assert again.report["label"] == "cmp" and again.report["mAP50-95"] < 0.5
    assert first.metrics_file.read_bytes() == recorded, "the recorded results stay"
    assert set(run.metrics) == keys_before, "track=False leaves the MLflow record alone"

    onnx = evaluate_experiment(harness.config, harness.settings(), predictor_factory=perfect, tracker_factory=harness.store.open, variant="onnx", label="cmp")  # fmt: skip
    assert onnx.metrics_file.parent.name == "coco_val_onnx_cmp"
    assert run.last("coco_onnx_cmp/val/mAP50-95") == pytest.approx(1.0)
    with pytest.raises(EvaluationError, match="letters, digits"):
        evaluate_experiment(harness.config, harness.settings(), predictor_factory=perfect, tracker_factory=harness.store.open, label="../up")  # fmt: skip

    from roadvision.training.cli import build_parser

    args = build_parser().parse_args(["evaluate", "--config", "c.yaml", "--label", "e4cmp", "--no-tracking", "--overwrite"])  # fmt: skip
    assert (args.label, args.no_tracking, args.overwrite) == ("e4cmp", True, True)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["evaluate", "--config", "c.yaml", "--label", "a/b"])
