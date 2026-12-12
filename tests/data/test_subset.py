"""Development subsets: deterministic, balanced per country and class, train-only."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from roadvision.data import cli
from roadvision.data.convert import MANIFEST_COLUMNS
from roadvision.data.subset import (
    BACKGROUND,
    SELECTION_NAME,
    SUMMARY_NAME,
    SubsetError,
    TrainImage,
    build_subset,
    load_subset,
    read_train_images,
    select,
    strata,
    subset_problems,
)
from roadvision.utils.config import DataConfig, load_yaml
from roadvision.utils.settings import get_settings

REPO = Path(__file__).resolve().parents[2]
COUNTRIES = {"Japan": 400, "India": 300, "Norway": 200}
# probability that an image holds each class (D00 common ... D40 rare), per country
PRESENCE = {
    "Japan": (0.55, 0.30, 0.25, 0.06),
    "India": (0.30, 0.10, 0.20, 0.35),  # potholes common, transverse cracks rare
    "Norway": (0.60, 0.25, 0.08, 0.03),
}


def synthetic_images(seed: int = 7) -> list[tuple[str, str, str, tuple[int, ...]]]:
    """(split, country, stem, objects per class): realistic imbalance and multi-class images."""
    rng = np.random.default_rng(seed)
    rows = []
    for country, n_train in COUNTRIES.items():
        for split, n in (("train", n_train), ("val", n_train // 8), ("test", n_train // 8)):
            for i in range(n):
                counts = tuple(
                    int(rng.integers(1, 4)) if rng.random() < p else 0 for p in PRESENCE[country]
                )
                rows.append((split, country, f"{country}_{split}_{i:05d}", counts))
    return rows


def write_dataset(root: Path, rows: list[tuple[str, str, str, tuple[int, ...]]]) -> Path:
    dataset = root / "data" / "processed" / "rdd2022_yolo"
    manifest_rows = []
    for split, country, stem, counts in rows:
        image, label = f"images/{split}/{stem}.jpg", f"labels/{split}/{stem}.txt"
        (dataset / image).parent.mkdir(parents=True, exist_ok=True)
        (dataset / label).parent.mkdir(parents=True, exist_ok=True)
        (dataset / image).write_bytes(stem.encode())
        lines = "".join(f"{c} 0.5 0.5 0.1 0.1\n" for c, n in enumerate(counts) for _ in range(n))
        (dataset / label).write_text(lines, encoding="utf-8")
        manifest_rows.append([split, country, stem, image, label, stem, 640, 480, 640, 480, "false", sum(counts)])  # fmt: skip
    with (dataset / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(manifest_rows)
    (dataset / "dataset.yaml").write_text("train: images/train\nval: images/val\nnames: {0: a}\n")
    return dataset


@pytest.fixture
def config(tmp_path: Path) -> DataConfig:
    write_dataset(tmp_path, synthetic_images())
    return DataConfig.model_validate(load_yaml(REPO / "configs" / "data.yaml")).with_root(tmp_path)


def train_images(config: DataConfig) -> list[TrainImage]:
    return read_train_images(Path(config.processed_dir), config.num_classes)


def test_repository_config_defines_dev50() -> None:
    config = DataConfig.model_validate(load_yaml(REPO / "configs" / "data.yaml"))
    assert config.subsets["dev50"].fraction == 0.5
    assert config.subsets["dev50"].strategy == "rarest_class"
    assert Path(config.subsets_dir) == Path("data/subsets")


def test_selection_is_deterministic_and_seeded(config: DataConfig) -> None:
    images = train_images(config)
    first = select(images, 4, 0.5, seed=42)
    assert first == select(list(reversed(images)), 4, 0.5, seed=42)  # input order is irrelevant
    assert first != select(images, 4, 0.5, seed=43)


def test_each_country_keeps_about_half_of_its_training_images(config: DataConfig) -> None:
    images = train_images(config)
    chosen = select(images, 4, 0.5, seed=42)
    for country, n in COUNTRIES.items():
        kept = sum(1 for i in images if i.country == country and i.stem in chosen)
        # ceil per stratum: at most one extra image per stratum (4 classes + background)
        assert n / 2 <= kept <= n / 2 + 5, (country, kept)


def test_every_class_of_every_country_survives_in_proportion(config: DataConfig) -> None:
    images = train_images(config)
    chosen = select(images, 4, 0.5, seed=42)
    for country in COUNTRIES:
        for class_id in range(4):
            total = sum(i.counts[class_id] for i in images if i.country == country)
            kept = sum(
                i.counts[class_id] for i in images if i.country == country and i.stem in chosen
            )
            assert total == 0 or kept > 0, (country, class_id)
            if total:
                assert 0.38 <= kept / total <= 0.62, (country, class_id, kept / total)


def test_multi_class_images_count_for_their_rarest_class() -> None:
    images = [
        TrainImage("a", "X", (5, 0, 0, 0)),
        TrainImage("b", "X", (3, 0, 0, 0)),
        TrainImage("c", "X", (2, 0, 0, 1)),  # crack + the only pothole
        TrainImage("d", "X", (0, 0, 0, 0)),
    ]
    assert strata(images, 4) == {"a": "0", "b": "0", "c": "3", "d": BACKGROUND}
    # the single pothole image forms its own stratum, and ceil(0.5 * 1) keeps it
    assert "c" in select(images, 4, 0.5, seed=0)


def test_rarity_is_measured_per_country() -> None:
    images = [
        TrainImage("in1", "India", (0, 1, 0, 3)),  # India: transverse rare, potholes common
        TrainImage("in2", "India", (0, 0, 0, 4)),
        TrainImage("jp1", "Japan", (0, 1, 0, 3)),  # Japan: potholes rarer than transverse
        TrainImage("jp2", "Japan", (0, 5, 0, 0)),
    ]
    stratum = strata(images, 4)
    assert stratum["in1"] == "1"
    assert stratum["jp1"] == "3"


def test_build_writes_selection_and_summary_and_leaves_val_test_alone(config: DataConfig) -> None:
    result = build_subset(config, "dev50")
    directory = result.directory
    with (directory / SELECTION_NAME).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((directory / SUMMARY_NAME).read_text(encoding="utf-8"))

    stems = [r["stem"] for r in rows]
    assert len(stems) == len(set(stems)) == sum(COUNTRIES.values())  # every train image, once
    assert not any("_val_" in s or "_test_" in s for s in stems)  # val/test never listed
    selected = [r for r in rows if r["selected"] == "true"]
    assert len(selected) == summary["selected_images"] == result.selected
    assert summary["excluded_images"] == len(rows) - len(selected)
    assert (
        summary["selection_sha256"]
        == hashlib.sha256((directory / SELECTION_NAME).read_bytes()).hexdigest()
    )
    assert summary["source"]["images"] == {
        "train": sum(COUNTRIES.values()),
        "val": sum(n // 8 for n in COUNTRIES.values()),
        "test": sum(n // 8 for n in COUNTRIES.values()),
    }
    assert set(summary["countries"]) == set(COUNTRIES)
    assert set(summary["classes"]) == {
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
        "pothole",
    }
    low, high = summary["object_share_range"]
    assert 0.38 <= low <= high <= 0.62
    assert Counter(r["stratum"] for r in rows)["background"] > 0


def test_build_is_byte_identical_when_repeated(config: DataConfig) -> None:
    first = build_subset(config, "dev50").directory
    before = {n: (first / n).read_bytes() for n in (SELECTION_NAME, SUMMARY_NAME)}
    second = build_subset(config, "dev50").directory
    assert {n: (second / n).read_bytes() for n in (SELECTION_NAME, SUMMARY_NAME)} == before


def test_selected_images_are_all_training_images(config: DataConfig) -> None:
    directory = build_subset(config, "dev50").directory
    stems, summary = load_subset(directory, Path(config.processed_dir))
    with (Path(config.processed_dir) / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        split_of = {r["stem"]: r["split"] for r in csv.DictReader(handle)}
    assert {split_of[s] for s in stems} == {"train"}
    assert len(stems) == summary["selected_images"]


def test_a_modified_selection_is_refused(config: DataConfig) -> None:
    directory = build_subset(config, "dev50").directory
    selection = directory / SELECTION_NAME
    selection.write_text(
        selection.read_text(encoding="utf-8").replace("false", "true", 1), encoding="utf-8"
    )
    problems = subset_problems(directory, Path(config.processed_dir))
    assert any("was modified" in p for p in problems)
    with pytest.raises(SubsetError):
        load_subset(directory, Path(config.processed_dir))


def test_a_subset_of_another_dataset_version_is_refused(config: DataConfig) -> None:
    directory = build_subset(config, "dev50").directory
    manifest = Path(config.processed_dir) / "manifest.csv"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert any(
        "another dataset version" in p
        for p in subset_problems(directory, Path(config.processed_dir))
    )


def test_unknown_subset_and_missing_dataset_fail_clearly(
    config: DataConfig, tmp_path: Path
) -> None:
    with pytest.raises(SubsetError, match="unknown subset"):
        build_subset(config, "nope")
    with pytest.raises(SubsetError, match="not found"):
        read_train_images(tmp_path / "missing", 4)


def test_cli_builds_every_configured_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "data.yaml").write_bytes((REPO / "configs" / "data.yaml").read_bytes())
    write_dataset(tmp_path, synthetic_images())
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert cli.main(["subset"]) == 0
        assert (tmp_path / "data" / "subsets" / "dev50" / SUMMARY_NAME).is_file()
        assert cli.main(["subset", "--name", "missing"]) == 2
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- brief phase 2
def test_selection_records_dataset_and_original_paths(config: DataConfig) -> None:
    result = build_subset(config, "dev50")
    with (result.directory / SELECTION_NAME).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    excluded = [r for r in rows if r["selected"] == "false"]
    assert excluded, "excluded IDs are recorded too"
    row = rows[0]
    assert row["image"] == f"images/train/{row['stem']}.jpg"
    assert row["original_image"] == f"{row['country']}/train/images/{row['stem']}.jpg"


def test_original_paths_are_checked_against_the_validated_table(config: DataConfig) -> None:
    table = Path(config.interim_dir) / "images.csv"
    table.parent.mkdir(parents=True)
    stem = read_train_images(Path(config.processed_dir), config.num_classes)[0].stem
    country = stem.split("_")[0]
    table.write_text(f"country,stem,image_file\n{country},{stem},{country}/x/{stem}.JPG\n")
    with pytest.raises(SubsetError, match="original paths differ"):
        build_subset(config, "dev50")


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("7 0.5 0.5 0.1 0.1", "out of range"),
        ("0 0.5 0.5 0 0.1", "zero or negative"),
        ("0 0.98 0.5 0.1 0.1", "outside the image"),
        ("0 0.5 0.5 0.1", "5 fields"),
    ],
)
def test_annotations_are_verified_before_selection(config: DataConfig, line: str, problem: str) -> None:  # fmt: skip
    root = Path(config.processed_dir)
    label = next((root / "labels" / "train").glob("*.txt"))
    label.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(SubsetError, match=problem):
        build_subset(config, "dev50")


def test_label_count_must_match_the_manifest(config: DataConfig) -> None:
    root = Path(config.processed_dir)
    label = next(p for p in (root / "labels" / "train").glob("*.txt") if p.read_text())
    label.write_text(label.read_text() + "0 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(SubsetError, match="the manifest says"):
        build_subset(config, "dev50")


def test_analysis_compares_full_training_split_and_selection(config: DataConfig) -> None:
    summary = build_subset(config, "dev50").summary
    assert summary["annotation_check"]["problems"] == 0
    full, selected = summary["analysis"]["full_train"], summary["analysis"]["selected"]
    assert selected["images"] == summary["selected_images"]
    assert set(full["box_size"]) >= {"640", "960", "1024"}
    for country, info in full["images_per_country"].items():
        chosen = selected["images_per_country"][country]
        assert chosen["multi_class_share"] == pytest.approx(info["multi_class_share"], abs=0.05)
    assert full["country_class_objects"]["India"]["pothole"] > 0
    assert full["class_pairs"], "class co-occurrence is reported"
    report = (Path(config.subsets_dir) / "dev50" / "report.md").read_text(encoding="utf-8")
    assert "Images per country" in report and "Box sizes" in report


# --------------------------------------------------------------------------- inspection
def test_inspect_recounts_the_subset_from_the_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "data.yaml").write_bytes((REPO / "configs" / "data.yaml").read_bytes())
    rows = synthetic_images()
    dataset = write_dataset(tmp_path, rows)
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert cli.main(["subset"]) == 0
        capsys.readouterr()
        out = tmp_path / "dev50.json"
        assert cli.main(["inspect", "--subset", "dev50", "--json", str(out)]) == 0
        info = json.loads(out.read_text())
        text = capsys.readouterr().out
        assert "Integrity: OK" in text and "| Norway |" in text

        selection = tmp_path / "data/subsets/dev50" / SELECTION_NAME
        with selection.open(encoding="utf-8", newline="") as handle:
            chosen = {r["stem"] for r in csv.DictReader(handle) if r["selected"] == "true"}
        picked = [r for r in rows if r[0] == "train" and r[2] in chosen]
        val = [r for r in rows if r[0] == "val"]
        assert info["train"]["images"] == len(picked) and info["val"]["images"] == len(val)
        assert info["train"]["boxes"] == sum(sum(r[3]) for r in picked)
        assert info["train"]["instances_per_class"]["pothole"] == sum(r[3][3] for r in picked)
        assert info["train"]["background_images"] == sum(not any(r[3]) for r in picked)
        assert info["train"]["countries"]["Norway"]["images"] == sum(r[1] == "Norway" for r in picked)  # fmt: skip
        assert info["storage_bytes"] > 0 and info["ok"] and info["problems"] == []

        stem = sorted(chosen)[0]  # damage one selected label: integrity must fail
        (dataset / "labels" / "train" / f"{stem}.txt").write_text("7 0.5 0.5 0.1 0.1\n")
        assert cli.main(["inspect"]) == 2
        assert "PROBLEM" in capsys.readouterr().out
        assert cli.main(["inspect", "--subset", "nope"]) == 2
    finally:
        get_settings.cache_clear()
