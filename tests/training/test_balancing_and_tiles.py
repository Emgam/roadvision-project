"""Class balancing (RFS, cls_pw), tiled training data, split protocols and run records."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from roadvision.data.protocols import build_protocol
from roadvision.data.tiling import MANIFEST_COLUMNS as TILE_COLUMNS
from roadvision.data.tiling import SOURCE_COLUMNS
from roadvision.training.callbacks import DatasetSizeMismatch
from roadvision.training.config import TrainConfig
from roadvision.training.sampling import class_factors, draw, repeat_factor_plan
from roadvision.training.train import TrainingError, TrainOptions
from roadvision.utils.config import load_data_config

from .builders import NAMES, write_train_config
from .conftest import Harness
from .test_train_config import raw


def only_run(harness: Harness):  # type: ignore[no-untyped-def]
    (run,) = harness.store.runs.values()
    return run


# --------------------------------------------------------------------------- RFS maths
def test_class_repeat_factors_follow_the_lvis_formula() -> None:
    # 100 images: class 0 in 50, class 1 in 10, class 2 in 1, class 3 in none
    presence = (
        [frozenset({0})] * 40 + [frozenset({0, 1})] * 10 + [frozenset({2})] + [frozenset()] * 49
    )
    factors = class_factors(presence, 4, threshold=0.25)
    assert factors[0] == 1.0  # f = 0.5 > t: never oversampled
    assert factors[1] == pytest.approx(math.sqrt(0.25 / 0.10))
    assert factors[2] == pytest.approx(math.sqrt(0.25 / 0.01))
    assert 3 not in factors  # absent class: no factor, no division by zero


def test_images_repeat_for_their_rarest_class_with_a_cap() -> None:
    presence = [frozenset({0})] * 90 + [frozenset({0, 1})] * 9 + [frozenset({1, 2})]
    keys = [f"img{i}" for i in range(100)]
    plan = repeat_factor_plan(presence, keys, num_classes=4, threshold=0.25, max_repeat=3.0, seed=0, class_names=NAMES)  # fmt: skip
    assert all(n == 1 for n in plan.repeats[:90]), "frequent-class images are listed once"
    assert plan.repeats[-1] == 3, "capped at max_repeat (sqrt(0.25/0.01) = 5)"
    assert plan.summary["listed_images"] == sum(plan.repeats)
    assert plan.summary["per_class"]["D10"]["listed_share"] > plan.summary["per_class"]["D10"]["image_share"]  # fmt: skip


def test_fractional_repeats_are_seeded_and_unbiased() -> None:
    draws = [draw(1.4, f"k{i}", seed=7) for i in range(4000)]
    assert draws == [draw(1.4, f"k{i}", seed=7) for i in range(4000)]
    assert set(draws) == {1, 2}
    assert sum(draws) / len(draws) == pytest.approx(1.4, abs=0.03)
    assert draws != [draw(1.4, f"k{i}", seed=8) for i in range(4000)]


def test_rfs_and_cls_pw_are_never_combined() -> None:
    with pytest.raises(ValueError, match="not both"):
        TrainConfig.model_validate(
            raw(data__sampling={"strategy": "repeat_factor"}, train__cls_pw=0.5)
        )
    weighted = TrainConfig.model_validate(raw(train__cls_pw=0.5))
    assert weighted.balancing == "cls_pw=0.5"
    assert TrainConfig.model_validate(raw(data__sampling={"strategy": "repeat_factor"}, data__subset=None)).balancing == "repeat_factor"  # fmt: skip
    with pytest.raises(ValueError):
        TrainConfig.model_validate(raw(train__cls_pw=1.5))


# --------------------------------------------------------------------------- RFS runs
def rfs_harness(harness: Harness, **sampling: object) -> Harness:
    harness.config = write_train_config(
        harness.project,
        data={"sampling": {"strategy": "repeat_factor", "threshold": 0.9, **sampling}},
    )
    return harness


def test_rfs_lists_rare_images_more_often_and_logs_the_plan(harness: Harness) -> None:
    rfs_harness(harness).run()
    lists = harness.run_dir / "subset"
    train = (lists / "train.txt").read_text().splitlines()
    val = (lists / "val.txt").read_text().splitlines()
    assert len(train) > 12 and len(set(train)) == 12, "every image listed, some repeated"
    assert len(val) == len(set(val)) == 6, "validation is never resampled"
    run = only_run(harness)
    assert run.params["data.sampling.strategy"] == "repeat_factor"
    assert run.params["train.balancing"] == "repeat_factor"
    assert run.params["sampling.listed_images"] == str(len(train))
    assert run.tags["train.images_loaded"] == str(len(train))
    assert "setup/sampling.json" in run.artifacts
    record = json.loads((harness.run_dir / "dataset.json").read_text())
    assert record["sampling"]["listed_images"] == len(train)


def test_rfs_run_stops_if_ultralytics_drops_repeated_lines(harness: Harness) -> None:
    rfs_harness(harness)
    harness.world.deduplicate_lists = True
    with pytest.raises(DatasetSizeMismatch, match="sampling would not be applied"):
        harness.run()
    assert only_run(harness).status == "FAILED"


def test_cls_pw_reaches_ultralytics_and_the_lists_stay_unresampled(harness: Harness) -> None:
    harness.config = write_train_config(harness.project, train={"cls_pw": 0.5})
    harness.run()
    assert harness.world.train_calls[0]["cls_pw"] == 0.5
    run = only_run(harness)
    assert run.params["train.balancing"] == "cls_pw=0.5"
    assert run.params["dataset.split_id"] == "main_80_10_10_seed42"


# --------------------------------------------------------------------------- tiles
def build_fake_tiles(harness: Harness, tiled: dict[str, int]) -> Path:
    """A tiled dataset: each stem in `tiled` replaced by that many tiles (crops of it)."""
    project = harness.project
    manifest = project.dataset_root / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = project.root / "data" / "processed" / "rdd2022_tiles1024"
    tile_rows, source_rows = [], []
    for row in rows:
        n = tiled.get(row["stem"], 0)
        source_rows.append([row["stem"], row["split"], row["country"], row["group"], 96, 96,
                            "true" if n else "false", "tiled" if n else "fits_one_window", 0.5,
                            48, 48, n, n, 0, 2, 2, 0, 0])  # fmt: skip
        for k in range(n):
            tile_id = f"{row['stem']}__x{k * 8:05d}_y00000"
            image, label = (
                f"images/{row['split']}/{tile_id}.jpg",
                f"labels/{row['split']}/{tile_id}.txt",
            )
            (out / image).parent.mkdir(parents=True, exist_ok=True)
            (out / label).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 48), (90, 90, 90)).save(out / image)
            (out / label).write_text(f"{k % 4} 0.5 0.5 0.2 0.2\n")
            tile_rows.append([row["split"], row["country"], tile_id, image, label, row["group"],
                              40, 48, 40, 48, "true", 1, row["stem"], 0.5, k * 8, 0, k * 8 + 40,
                              48, 1, 0, 0])  # fmt: skip
    for name, header, body in (("manifest.csv", TILE_COLUMNS, tile_rows), ("sources.csv", SOURCE_COLUMNS, source_rows)):  # fmt: skip
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(body)
    import hashlib

    summary = {
        "source_manifest_md5": hashlib.md5(manifest.read_bytes()).hexdigest(),
        "settings": {"tile_size": 1024, "overlap": 0.2, "source_scale": 0.5},
    }
    (out / "summary.json").write_text(json.dumps(summary))
    (out / "dataset.yaml").write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": NAMES}))  # fmt: skip
    return out


def test_tiled_images_are_replaced_by_their_tiles_in_their_own_split(harness: Harness) -> None:
    train_stem, val_stem = "Czech_000001", "Czech_000013"
    build_fake_tiles(harness, {train_stem: 3, val_stem: 2})
    harness.config = write_train_config(
        harness.project, data={"tiles": "data/processed/rdd2022_tiles1024"}, train={"imgsz": 1024}
    )
    harness.run()
    lists = harness.run_dir / "subset"
    train = (lists / "train.txt").read_text().splitlines()
    val = (lists / "val.txt").read_text().splitlines()
    assert not any(f"/{train_stem}.jpg" in line for line in train)
    assert sum(f"/{train_stem}__x" in line for line in train) == 3
    assert sum(f"/{val_stem}__x" in line for line in val) == 2
    assert not any(f"{train_stem}__" in line for line in val), "no tile crosses splits"
    assert len(train) == 11 + 3 and len(val) == 5 + 2
    run = only_run(harness)
    assert run.params["dataset.tiles"] == "rdd2022_tiles1024"
    assert run.params["dataset.train_tiles"] == "3"
    assert run.params["dataset.tiles_tile_size"] == "1024"
    metrics = json.loads((harness.run_dir / "metrics.json").read_text())
    assert metrics["dataset"]["tiles"] == "rdd2022_tiles1024"


def test_tiles_cut_from_another_dataset_version_are_refused(harness: Harness) -> None:
    out = build_fake_tiles(harness, {"Czech_000001": 2})
    summary = json.loads((out / "summary.json").read_text())
    (out / "summary.json").write_text(json.dumps({**summary, "source_manifest_md5": "0" * 32}))
    harness.config = write_train_config(harness.project, data={"tiles": "data/processed/rdd2022_tiles1024"})  # fmt: skip
    with pytest.raises(TrainingError, match="another dataset version"):
        harness.run()


def test_resuming_on_other_image_lists_is_refused(harness: Harness) -> None:
    out = build_fake_tiles(harness, {"Czech_000001": 2})
    harness.config = write_train_config(harness.project, data={"tiles": "data/processed/rdd2022_tiles1024"})  # fmt: skip
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    harness.world.interrupt_at_epoch = None
    import shutil

    shutil.rmtree(out)  # re-tiled with other settings: same config file, other lists
    build_fake_tiles(harness, {"Czech_000001": 3})
    with pytest.raises(TrainingError, match="other image lists"):
        harness.run()


# --------------------------------------------------------------------------- protocol
def test_a_protocol_run_trains_on_its_own_split_and_says_so(harness: Harness) -> None:
    config = load_data_config(settings=harness.settings())
    directory = build_protocol(config, "p60_20_20").directory
    harness.config = write_train_config(harness.project, data={"split_protocol": "p60_20_20"})
    harness.run()
    with (directory / "assignment.csv").open(encoding="utf-8", newline="") as handle:
        expected = Counter(r["split"] for r in csv.DictReader(handle))
    lists = harness.run_dir / "subset"
    for split in ("train", "val", "test"):
        assert len((lists / f"{split}.txt").read_text().splitlines()) == expected[split]
    run = only_run(harness)
    assert run.params["dataset.split_id"] == "protocol_p60_20_20_seed42"
    assert run.tags["split_id"] == "protocol_p60_20_20_seed42"


def test_protocols_do_not_mix_with_subsets_or_tiles() -> None:
    with pytest.raises(ValueError, match="split_protocol"):
        TrainConfig.model_validate(raw(data__subset=None, data__split_protocol="p", data__train_subset="dev50"))  # fmt: skip


# --------------------------------------------------------------------------- run records
def test_early_stopping_best_epoch_and_gpu_memory_are_recorded(harness: Harness) -> None:
    harness.world.early_stop_at_epoch = 2
    readings = iter([1.25, 1.5, 1.4])
    harness.run(TrainOptions(device="cpu", workers=0, memory_probe=lambda: next(readings)))
    state = harness.state()
    assert state["stopping_reason"] == "early_stopping" and state["epochs_done"] == 2
    assert state["gpu_mem_peak_gb"] == 1.5
    metrics = json.loads((harness.run_dir / "metrics.json").read_text())
    assert metrics["training"]["stopping_reason"] == "early_stopping"
    assert metrics["training"]["best_epoch"] == 2
    assert metrics["training"]["epochs_max"] == 3
    run = only_run(harness)
    assert run.steps("gpu/mem_reserved_gb") == [1, 2]
    assert run.last("final/gpu_mem_peak_gb") == 1.5
    assert run.tags["train.stopping_reason"] == "early_stopping"


def test_an_interrupted_run_records_why(harness: Harness) -> None:
    harness.world.interrupt_at_epoch = 2
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    assert harness.state()["stopping_reason"] == "interrupted"
