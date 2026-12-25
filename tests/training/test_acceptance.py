"""Paired bootstrap and ``roadvision-train accept``: the promotion conditions for a candidate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from roadvision.training import cli
from roadvision.training.acceptance import (
    AcceptanceError,
    curve_diagnostics,
    recipe_differences,
    run_acceptance,
)
from roadvision.training.bootstrap import MatchTable, paired_bootstrap
from roadvision.training.checkpoint import publish_checkpoint
from roadvision.training.coco_eval import Box, ImageInfo, evaluate
from roadvision.training.config import load_train_config
from roadvision.training.final_eval import evaluate_experiment
from roadvision.utils.settings import get_settings

from .builders import REPO_ROOT, write_train_config
from .conftest import Harness
from .test_final_eval_and_report import oracle

NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


# ----------------------------------------------------------------------------- bootstrap
def synthetic(jitter: float, seed: int = 0, n_images: int = 40):  # type: ignore[no-untyped-def]
    """Images in two countries, ground truth, and detections of it moved by `jitter`."""
    rng = np.random.default_rng(seed)
    truth_rng = np.random.default_rng(1234)  # the same ground truth for every model
    images, truth, dets = {}, [], []
    for i in range(n_images):
        key = f"img{i:03d}"
        images[key] = ImageInfo(key, 600, 400, "A" if i % 3 else "B")
        for _ in range(int(truth_rng.integers(0, 4))):
            c = int(truth_rng.integers(0, 4))
            x0, y0 = truth_rng.uniform(0, 0.7, 2)
            w, h = truth_rng.uniform(0.05, 0.3, 2)
            truth.append(Box(key, c, x0, y0, x0 + w, y0 + h))
    for gt in truth:
        dx, dy = rng.normal(0, jitter, 2)
        dets.append(Box(gt.image, gt.class_id, gt.x0 + dx, gt.y0 + dy, gt.x1 + dx, gt.y1 + dy, float(rng.uniform(0.3, 1))))  # fmt: skip
    for key in images:  # false positives
        for _ in range(int(rng.integers(0, 3))):
            x0, y0 = rng.uniform(0, 0.8, 2)
            dets.append(Box(key, int(rng.integers(0, 4)), x0, y0, x0 + 0.1, y0 + 0.1, float(rng.uniform(0, 0.6))))  # fmt: skip
    return images, truth, dets


def test_unit_weights_reproduce_the_evaluator_exactly() -> None:
    images, truth, dets = synthetic(jitter=0.01)
    table = MatchTable.build(dets, truth, images, NAMES)
    mine, theirs = table.scores(), evaluate(dets, truth, images, NAMES)
    assert mine["mAP50"] == pytest.approx(theirs["mAP50"], abs=1e-12)
    assert mine["mAP50-95"] == pytest.approx(theirs["mAP50-95"], abs=1e-12)
    for name, values in theirs["per_class"].items():
        assert mine["per_class"][name]["AP50-95"] == pytest.approx(values["AP50-95"], abs=1e-12)
    doubled = table.scores(np.full(len(images), 2.0))
    assert doubled["mAP50-95"] == pytest.approx(mine["mAP50-95"]), "counting every image twice"


def test_paired_bootstrap_is_zero_for_one_model_and_positive_for_a_better_one() -> None:
    images, truth, good = synthetic(jitter=0.004, seed=1)
    _, _, poor = synthetic(jitter=0.03, seed=2)
    tables = {
        "good": MatchTable.build(good, truth, images, NAMES),
        "copy": MatchTable.build(good, truth, images, NAMES),
        "poor": MatchTable.build(poor, truth, images, NAMES),
    }
    strata = [images[k].country for k in tables["good"].images]
    result = paired_bootstrap(tables, strata, [("good", "copy"), ("good", "poor")], resamples=200)
    same = result["differences"]["good - copy"]["mAP50-95"]
    assert same["low"] == same["high"] == same["point"] == 0.0
    better = result["differences"]["good - poor"]["mAP50-95"]
    assert better["point"] > 0 and better["low"] > 0 and better["share_not_better"] == 0.0
    assert result["strata"] == {"A": 26, "B": 14}
    again = paired_bootstrap(tables, strata, [("good", "poor")], resamples=200)
    assert again["differences"]["good - poor"] == result["differences"]["good - poor"], "seeded"


# ---------------------------------------------------------------------- training curves
def test_curve_diagnostics_flag_overfitting_and_unstable_validation() -> None:
    rows = []
    for epoch in range(1, 21):
        val = 1.0 + (0.02 * (epoch - 10) if epoch > 10 else -0.01 * epoch)  # rises after 10
        train = 2 - 0.05 * epoch  # keeps falling
        row = {"epoch": epoch, "metrics/mAP50-95(B)": 0.10 + 0.005 * epoch}
        if epoch == 15:
            row["metrics/mAP50-95(B)"] -= 0.03  # one unstable epoch
        for name in ("box", "cls", "dfl"):
            row[f"train/{name}_loss"], row[f"val/{name}_loss"] = train, val
        rows.append(row)
    found = curve_diagnostics(rows)
    assert found["overfitting_signal"] and set(found["rising_val_losses"]) == {"box", "cls", "dfl"}
    assert found["unstable"] and found["largest_fall"] == pytest.approx(0.025)  # 0.170 -> 0.145
    assert found["best_epoch"] == 20 and found["epochs"] == 20
    steady = [{**r, "val/box_loss": 1.0, "val/cls_loss": 1.0, "val/dfl_loss": 1.0, "metrics/mAP50-95(B)": 0.1 + 0.001 * r["epoch"]} for r in rows]  # fmt: skip
    calm = curve_diagnostics(steady)
    assert not calm["overfitting_signal"] and not calm["unstable"]


def test_a_recipe_change_outside_the_allowed_fields_is_found(harness: Harness) -> None:
    e1 = load_train_config(REPO_ROOT / "configs" / "train" / "colab_E1_yolo11n_dev50_640.yaml", REPO_ROOT)  # fmt: skip
    drifted = e1.model_copy(update={"train": e1.train.model_copy(update={"lr0": 0.02})})
    assert recipe_differences(drifted, e1) == {"train.lr0": (0.02, 0.01)}


# ---------------------------------------------------------------------- end to end
def _config(harness: Harness, name: str) -> Path:
    return write_train_config(harness.project, name=f"{name}.yaml", experiment={"id": name.upper(), "name": name, "description": name})  # fmt: skip


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _publish_everything(harness: Harness, config: Path, name: str, median_ms: float) -> None:
    """What checkpoint, dvc add, roadvision-model export and benchmark would leave behind."""
    root = harness.project.root
    if name == "cand":
        publish_checkpoint(config, harness.settings())
        (root / "models" / "checkpoints" / f"{name}.dvc").write_text("outs: []\n")
        weights_sha = json.loads((root / "models" / "checkpoints" / name / "model.json").read_text())["weights_sha256"]  # fmt: skip
    else:
        weights_sha = "0" * 64
    state = json.loads((harness.project.runs / name / "roadvision_run.json").read_text())
    folder = root / "models" / "onnx" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.onnx").write_bytes(f"onnx graph of {name}".encode())
    card = {
        "file": "model.onnx", "sha256": _sha(folder / "model.onnx"), "imgsz": 640,
        "classes": {"0": "D00", "1": "D10", "2": "D20", "3": "D40"},
        "input": {"name": "images", "shape": [1, 3, 640, 640], "dtype": "float32"},
        "output": {"shape": [1, 8, 8400]},
        "source": {"weights_sha256": weights_sha, "mlflow_run_id": state["mlflow_run_id"]},
    }  # fmt: skip
    (folder / "model_card.json").write_text(json.dumps(card))
    (root / "models" / "onnx" / f"{name}.dvc").write_text("outs: []\n")
    bench = root / "reports" / "bench"
    bench.mkdir(parents=True, exist_ok=True)
    report = {"images": 200, "machine": {"processor": "same laptop"}, "backends": {"onnxruntime": {"median_ms": median_ms, "p90_ms": median_ms * 1.2, "agreement_with_pytorch": {"share": 0.996}}}}  # fmt: skip
    (bench / f"{name}.json").write_text(json.dumps(report))


@pytest.fixture
def three_runs(harness: Harness) -> dict[str, Path]:
    """cand (perfect boxes), base (shifted), ref (shifted more), scored with label 'cmp'."""
    configs = {name: _config(harness, name) for name in ("cand", "base", "ref")}
    shifts = {"cand": 0.0, "base": 0.03, "ref": 0.06}
    for name, config in configs.items():
        harness.run(config=config)
        evaluate_experiment(config, harness.settings(), predictor_factory=oracle(harness.project.dataset_root, shift=shifts[name]), tracker_factory=harness.store.open, label="cmp", track=False, save_predictions=True)  # fmt: skip
    return configs


def test_without_lineage_and_onnx_the_verdict_is_incomplete(harness: Harness, three_runs: dict[str, Path]) -> None:  # fmt: skip
    outcome = run_acceptance(three_runs["cand"], three_runs["base"], harness.settings(), reference=three_runs["ref"], label="cmp", resamples=50)  # fmt: skip
    status = {c.name: c.status for c in outcome.checks}
    assert outcome.verdict == "incomplete"
    assert status["same evaluation for every model"] == "pass"
    assert status["recipe = ref except data.train_subset"] == "pass"
    assert status["mAP50-95 above the baseline"] == "pass"
    assert status["recall not below the baseline"] == "pass"
    assert status["checkpoint integrity"] == "pending"
    assert outcome.summary["bootstrap"]["differences"]["cand - base"]["mAP50-95"]["low"] > 0
    assert (outcome.files[0]).name == "acceptance.json" and outcome.files[1].is_file()
    assert "Verdict: incomplete" in outcome.files[1].read_text()


def test_every_condition_met_is_accepted_and_nothing_is_registered(harness: Harness, three_runs: dict[str, Path]) -> None:  # fmt: skip
    for name in ("cand", "base"):
        _publish_everything(harness, three_runs[name], name, median_ms=100.0 if name == "base" else 104.0)  # fmt: skip
    evaluate_experiment(three_runs["cand"], harness.settings(), predictor_factory=oracle(harness.project.dataset_root), tracker_factory=harness.store.open, variant="onnx", label="cmp", track=False)  # fmt: skip
    outcome = run_acceptance(three_runs["cand"], three_runs["base"], harness.settings(), reference=three_runs["ref"], label="cmp", benchmarks=Path("reports/bench"), resamples=50)  # fmt: skip
    failing = [
        (c.name, c.status, c.detail) for c in outcome.checks if c.gate and c.status != "pass"
    ]
    assert outcome.verdict == "accepted", failing
    assert not (harness.project.root / "mlruns").exists()
    assert all(not r.name.startswith("registry") for r in harness.store.runs.values())

    with pytest.raises(AcceptanceError, match="already exists"):
        run_acceptance(three_runs["cand"], three_runs["base"], harness.settings(), label="cmp", resamples=0)  # fmt: skip

    # the export loses accuracy: 0.3 point below best.pt -> rejected
    onnx_file = harness.project.runs / "cand" / "coco_val_onnx_cmp" / "metrics.json"
    report = json.loads(onnx_file.read_text())
    report["mAP50-95"] -= 0.003
    onnx_file.write_text(json.dumps(report))
    worse = run_acceptance(three_runs["cand"], three_runs["base"], harness.settings(), reference=three_runs["ref"], label="cmp", benchmarks=Path("reports/bench"), resamples=0, overwrite=True)  # fmt: skip
    assert worse.verdict == "rejected"
    assert {c.name: c.status for c in worse.checks}["ONNX within 0.20 point of PyTorch"] == "fail"


def test_a_candidate_worse_than_the_champion_is_rejected(harness: Harness, three_runs: dict[str, Path]) -> None:  # fmt: skip
    outcome = run_acceptance(three_runs["ref"], three_runs["cand"], harness.settings(), label="cmp", resamples=20, out=Path("reports/acceptance/swapped"))  # fmt: skip
    assert outcome.verdict == "rejected"
    status = {c.name: c.status for c in outcome.checks}
    assert status["mAP50-95 above the baseline"] == "fail"
    assert status["no class AP50-95 below the baseline by more than 0.50 point"] == "fail"


def test_results_of_different_datasets_are_not_compared(harness: Harness, three_runs: dict[str, Path]) -> None:  # fmt: skip
    path = harness.project.runs / "base" / "coco_val_cmp" / "metrics.json"
    report = json.loads(path.read_text())
    report["dataset"]["dvc_md5"] = "another-dataset.dir"
    path.write_text(json.dumps(report))
    outcome = run_acceptance(three_runs["cand"], three_runs["base"], harness.settings(), label="cmp", resamples=0)  # fmt: skip
    check = next(c for c in outcome.checks if c.name == "same evaluation for every model")
    assert check.status == "fail" and "dvc_md5 differs" in check.detail
    assert outcome.verdict == "rejected"


def test_accept_cli_exit_codes(harness: Harness, three_runs: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(harness.project.root))
    get_settings.cache_clear()
    try:
        base = ["accept", "--candidate", str(three_runs["cand"]), "--baseline", str(three_runs["base"]), "--label", "cmp", "--resamples", "20"]  # fmt: skip
        assert cli.main(base) == cli.EXIT_INCOMPLETE
        assert "verdict: INCOMPLETE" in capsys.readouterr().out
        swapped = ["accept", "--candidate", str(three_runs["ref"]), "--baseline", str(three_runs["cand"]), "--label", "cmp", "--resamples", "0"]  # fmt: skip
        assert cli.main(swapped) == cli.EXIT_REJECTED
        assert cli.main(base) == 2, "an earlier report is kept"
    finally:
        get_settings.cache_clear()
