"""Statistics, report files and the `roadvision-data` command, end to end."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from roadvision.data import cli
from roadvision.data.stats import compute_statistics, describe, summarize_validation, valid_boxes
from roadvision.data.validate import ValidationResult, validate_dataset
from roadvision.utils.paths import remove_tree
from roadvision.utils.settings import get_settings

from .http_server import FakeServer
from .synthetic import SyntheticDataset, zip_country


@pytest.fixture
def result(synthetic_dataset: SyntheticDataset) -> ValidationResult:
    return validate_dataset(synthetic_dataset.config)


# --------------------------------------------------------------------------- statistics
def test_describe() -> None:
    stats = describe(np.arange(1, 101))
    assert stats == {
        "n": 100,
        "mean": 50.5,
        "p5": 5.95,
        "p25": 25.75,
        "p50": 50.5,
        "p75": 75.25,
        "p95": 95.05,
    }
    assert describe([]) is None


def test_summary_counts(result: ValidationResult) -> None:
    summary = summarize_validation(result)
    czech = summary["countries"]["Czech"]
    assert czech == {
        "images_found": 10,
        "annotations_found": 10,
        "expected_images": 11,
        "matches_expected": False,
        "usable_images": 6,
        "objects": 18,
        "valid_objects": 9,  # only objects in usable images count
    }
    assert summary["countries"]["China_Drone"]["matches_expected"] is True
    assert summary["exact_duplicates"] == {"groups": 1, "images": 2}
    assert summary["issues"]["image_unreadable"]["severity"] == "error"
    severities = [v["severity"] for v in summary["issues"].values()]
    assert severities == sorted(severities, key=["error", "warning", "info"].index)


def test_class_counts_only_include_training_objects(
    result: ValidationResult, synthetic_dataset: SyntheticDataset
) -> None:
    stats = compute_statistics(result, synthetic_dataset.config)
    assert stats["class_counts"]["China_Drone"] == {
        "longitudinal_crack": 1,
        "transverse_crack": 0,
        "alligator_crack": 1,
        "pothole": 1,
    }
    total = stats["class_counts"]["total"]
    assert sum(total.values()) == len(valid_boxes(result)) == 12
    assert stats["other_labels"] == {"D43": {"Czech": 1}}
    assert stats["images"]["Czech"]["background"] == 1
    assert stats["images"]["China_Drone"]["resolutions"] == {"512x512": 2}


def test_boxes_are_clipped_before_measuring(result: ValidationResult) -> None:
    clipped = [b for b in valid_boxes(result) if b.country == "Czech" and b.x1 == 600]
    assert clipped and all(b.x1 <= b.image_width for b in clipped)


def test_small_after_resize_uses_the_long_side(
    result: ValidationResult, synthetic_dataset: SyntheticDataset
) -> None:
    """China_Drone D00 box is 6 px wide in a 512 px image: 7.5 px at imgsz 640, 12 px at 1024."""
    stats = compute_statistics(result, synthetic_dataset.config)["small_after_resize"]["imgsz"]
    assert stats["640"]["by_country"]["China_Drone"] == pytest.approx(1 / 3, abs=1e-4)
    assert stats["1024"]["by_country"]["China_Drone"] == 0.0


def test_statistics_are_json_serialisable(
    result: ValidationResult, synthetic_dataset: SyntheticDataset
) -> None:
    json.dumps(compute_statistics(result, synthetic_dataset.config))
    json.dumps(summarize_validation(result))


# --------------------------------------------------------------------------- command line
@pytest.fixture
def project(synthetic_dataset: SyntheticDataset, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(synthetic_dataset.root))
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()
    return synthetic_dataset.root


def outputs(root: Path) -> dict[str, bytes]:
    files = sorted(
        p
        for d in ("reports/data", "data/interim/rdd2022")
        for p in (root / d).rglob("*")
        if p.is_file()
    )
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in files}


def test_validate_command_writes_every_output(project: Path) -> None:
    assert cli.main(["validate"]) == 0

    produced = set(outputs(project))
    assert produced == {
        "data/interim/rdd2022/images.csv",
        "data/interim/rdd2022/objects.csv",
        "reports/data/README.md",
        "reports/data/dataset_stats.json",
        "reports/data/issues.csv",
        "reports/data/validation_summary.json",
        "reports/data/figures/class_distribution.png",
        "reports/data/figures/box_size_by_class.png",
        "reports/data/figures/small_boxes_after_resize.png",
        "reports/data/figures/objects_per_image.png",
    }
    report = (project / "reports/data/README.md").read_text(encoding="utf-8")
    assert "| Czech | 10 | 11 | **no** |" in report
    assert "`image_unreadable`" in report
    assert "![class_distribution](figures/class_distribution.png)" in report


def test_outputs_are_deterministic(project: Path) -> None:
    assert cli.main(["validate", "--workers", "2"]) == 0
    first = outputs(project)
    assert cli.main(["validate", "--workers", "1"]) == 0
    assert outputs(project) == first


def test_stale_report_files_are_removed(project: Path) -> None:
    stale = project / "reports" / "data" / "figures" / "old_figure.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    cli.main(["validate"])
    assert not stale.exists()


def test_strict_mode_fails_on_errors(project: Path) -> None:
    assert cli.main(["validate", "--strict"]) == 1
    assert cli.main(["validate", "--strict", "--countries", "China_Drone"]) == 0


def test_unknown_country_is_rejected(project: Path) -> None:
    assert cli.main(["validate", "--countries", "Atlantis"]) == 2


def test_invalid_settings_are_reported_not_raised(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROADVISION_NUM_WORKERS", "-3")
    get_settings.cache_clear()
    assert cli.main(["validate"]) == 2


def test_download_then_validate_commands(
    project: Path, synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """The real command sequence, with the official server replaced by a local one."""
    config_path = synthetic_dataset.config_path
    reference = validate_dataset(synthetic_dataset.config)
    with FakeServer() as server:
        for country in synthetic_dataset.config.countries:
            archive = zip_country(synthetic_dataset, country, tmp_path / f"{country}.zip")
            name = synthetic_dataset.config.source.archive_name(country)
            server.files[f"/{name}"] = archive.read_bytes()
        text = config_path.read_text(encoding="utf-8")
        original_url = synthetic_dataset.config.source.base_url
        config_path.write_text(text.replace(original_url, server.url), encoding="utf-8")
        remove_tree(Path(synthetic_dataset.config.raw_dir))

        assert cli.main(["download"]) == 0
        assert cli.main(["validate"]) == 0

    rebuilt = validate_dataset(synthetic_dataset.config)
    assert rebuilt.issues == reference.issues
    assert [r.md5 for r in rebuilt.images] == [r.md5 for r in reference.images]
    assert (project / "data" / "archives" / "RDD2022_Czech.zip").is_file()
