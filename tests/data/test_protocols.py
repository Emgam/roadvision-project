"""Experimental split protocols: separate from the main split, leakage-free, reproducible."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

from roadvision.data.protocols import (
    ASSIGNMENT_NAME,
    ProtocolError,
    build_protocol,
    load_assignment,
    protocol_problems,
)
from roadvision.data.verify import verify_dataset
from roadvision.utils.config import DataConfig, load_yaml

from .test_subset import REPO, synthetic_images, write_dataset


@pytest.fixture
def config(tmp_path: Path) -> DataConfig:
    rows = synthetic_images()
    # near-duplicate groups of 3 images (same group id), which must stay together
    grouped = [(s, c, stem, counts) for s, c, stem, counts in rows]
    dataset = write_dataset(tmp_path, grouped)
    manifest = dataset / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        table = list(csv.reader(handle))
    for k, row in enumerate(table[1:]):
        row[5] = f"group_{k // 3}"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(table)
    return DataConfig.model_validate(load_yaml(REPO / "configs" / "data.yaml")).with_root(tmp_path)


def test_repository_defines_a_60_20_20_protocol_with_its_own_split_id() -> None:
    config = DataConfig.model_validate(load_yaml(REPO / "configs" / "data.yaml"))
    assert config.protocols["p60_20_20"].ratios == {"train": 0.6, "val": 0.2, "test": 0.2}
    assert config.split_id == "main_80_10_10_seed42"
    assert config.protocol_split_id("p60_20_20") == "protocol_p60_20_20_seed42"


def test_protocol_ratios_must_sum_to_one() -> None:
    raw = load_yaml(REPO / "configs" / "data.yaml")
    raw["protocols"]["bad"] = {"train": 0.6, "val": 0.3, "test": 0.3, "seed": 1}
    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        DataConfig.model_validate(raw)


def test_protocol_reaches_its_ratios_without_splitting_groups(config: DataConfig) -> None:
    result = build_protocol(config, "p60_20_20")
    rows = load_assignment(result.directory)
    shares = Counter(r["split"] for r in rows)
    total = sum(shares.values())
    assert shares["train"] / total == pytest.approx(0.6, abs=0.02)
    assert shares["val"] / total == pytest.approx(0.2, abs=0.02)
    groups: dict[str, set[str]] = {}
    for row in rows:
        groups.setdefault(row["group"], set()).add(row["split"])
    assert all(len(s) == 1 for s in groups.values())
    assert result.summary["leakage_audit"]["groups_spanning_splits"] == 0
    for country, counts in result.summary["images_by_country"].items():
        n = sum(counts.values())
        assert counts["test"] / n == pytest.approx(0.2, abs=0.05), country


def test_main_split_is_untouched_and_recorded(config: DataConfig) -> None:
    manifest = Path(config.processed_dir) / "manifest.csv"
    before = manifest.read_bytes()
    result = build_protocol(config, "p60_20_20")
    assert manifest.read_bytes() == before
    rows = load_assignment(result.directory)
    assert {r["main_split"] for r in rows} == {"train", "val", "test"}
    assert sum(result.summary["from_main_split"].values()) == len(rows)
    assert result.summary["experimental"] is True


def test_protocol_is_reproducible_and_seeded(config: DataConfig) -> None:
    first = (build_protocol(config, "p60_20_20").directory / ASSIGNMENT_NAME).read_bytes()
    assert (build_protocol(config, "p60_20_20").directory / ASSIGNMENT_NAME).read_bytes() == first


def test_modified_assignment_or_other_dataset_is_refused(config: DataConfig) -> None:
    directory = build_protocol(config, "p60_20_20").directory
    dataset = Path(config.processed_dir)
    assert protocol_problems(directory, dataset) == []
    checks = {c.name: c for c in verify_dataset(dataset, dataset.parents[2], protocols={"p60_20_20": directory})}  # fmt: skip
    assert checks["protocol p60_20_20"].status == "ok"
    assignment = directory / ASSIGNMENT_NAME
    assignment.write_text(assignment.read_text().replace(",val,", ",train,", 1))
    assert any("modified" in p for p in protocol_problems(directory, dataset))


def test_unknown_protocol_fails_clearly(config: DataConfig) -> None:
    with pytest.raises(ProtocolError, match="unknown protocol"):
        build_protocol(config, "nope")
