from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest

from roadvision.data.validate import (
    DatasetStructureError,
    IssueCode,
    Severity,
    ValidationResult,
    check_object,
    validate_dataset,
)
from roadvision.data.voc import VocObject

from .synthetic import EXPECTED, USABLE, SyntheticDataset

CODES = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}


def obj(label: str, *box: float) -> VocObject:
    return VocObject(label, *box)


# --------------------------------------------------------------------------- single objects
@pytest.mark.parametrize(
    ("box", "valid", "codes"),
    [
        ((10, 10, 100, 100), True, set()),
        ((0, 0, 600, 600), True, set()),
        ((-5, 10, 100, 100), True, {IssueCode.OUT_OF_BOUNDS}),
        ((500, 500, 700, 590), True, {IssueCode.OUT_OF_BOUNDS}),
        ((10, 10, 12, 100), True, {IssueCode.TINY_BOX}),
        ((10, 10, 10, 100), False, {IssueCode.DEGENERATE_BOX}),
        ((10, 50, 100, 40), False, {IssueCode.DEGENERATE_BOX}),
        ((601, 10, 700, 100), False, {IssueCode.OUTSIDE_IMAGE}),
        ((598, 10, 700, 100), True, {IssueCode.OUT_OF_BOUNDS, IssueCode.TINY_BOX}),
    ],
)
def test_check_object_geometry(
    box: tuple[float, float, float, float], valid: bool, codes: set[IssueCode]
) -> None:
    ok, issues = check_object(obj("D00", *box), 600, 600, CODES, tiny_box_side_px=4)
    assert ok is valid
    assert {code for code, _ in issues} == codes


def test_unknown_label_is_reported_and_invalid() -> None:
    ok, issues = check_object(obj("D43", 10, 10, 100, 100), 600, 600, CODES, 4)
    assert not ok
    assert [code for code, _ in issues] == [IssueCode.UNKNOWN_LABEL]


def test_geometry_is_skipped_without_a_reference_size() -> None:
    ok, issues = check_object(obj("D00", 10, 10, 9000, 100), None, None, CODES, 4)
    assert ok and issues == []


# --------------------------------------------------------------------------- whole dataset
@pytest.fixture
def result(synthetic_dataset: SyntheticDataset) -> ValidationResult:
    return validate_dataset(synthetic_dataset.config, workers=1)


def test_every_defect_is_reported_exactly_where_expected(result: ValidationResult) -> None:
    found: dict[str, set[IssueCode]] = defaultdict(set)
    for issue in result.issues:
        if issue.stem:
            found[issue.stem].add(issue.code)
    for stem, codes in EXPECTED.items():
        assert found.get(stem, set()) == codes, stem


def test_country_count_mismatch(result: ValidationResult) -> None:
    country_level = [i for i in result.issues if not i.stem]
    assert [(i.country, i.code) for i in country_level] == [("Czech", IssueCode.COUNT_MISMATCH)]
    assert "found 10 images, paper reports 11" in country_level[0].detail


def test_usable_flags(result: ValidationResult) -> None:
    assert {r.stem for r in result.images if r.usable} == USABLE


def test_records_carry_measurements(result: ValidationResult) -> None:
    records = {r.stem: r for r in result.images}
    first = records["Czech_000001"]
    assert (first.width, first.height, first.mode) == (600, 600, "RGB")
    assert first.image_file == "Czech/train/images/Czech_000001.jpg"
    assert first.md5 == records["Czech_000010"].md5
    assert first.n_objects == 2 and first.n_valid_objects == 2

    mismatch = records["Czech_000009"]
    assert (mismatch.xml_width, mismatch.width) == (640, 600)
    assert mismatch.n_objects == 6 and mismatch.n_valid_objects == 1

    assert records["Czech_000007"].image_file == ""
    assert records["Czech_000006"].annotation_file == ""


def test_object_records(result: ValidationResult) -> None:
    objects = {(o.stem, o.index): o for o in result.objects}
    unknown = objects[("Czech_000002", 1)]
    assert unknown.label == "D43" and unknown.class_id is None and not unknown.valid
    clipped = objects[("Czech_000002", 2)]
    assert clipped.valid and clipped.issues == [IssueCode.OUT_OF_BOUNDS]
    floats = objects[("Czech_000009", 5)]
    assert (floats.xmin, floats.ymin, floats.xmax, floats.ymax) == (200.5, 210.25, 260.75, 270.0)


def test_severities_are_consistent(result: ValidationResult) -> None:
    errors = {i.code for i in result.issues if i.severity is Severity.ERROR}
    assert IssueCode.IMAGE_UNREADABLE in errors
    assert IssueCode.OUT_OF_BOUNDS not in errors


def test_parallel_workers_give_identical_results(
    synthetic_dataset: SyntheticDataset, result: ValidationResult
) -> None:
    parallel = validate_dataset(synthetic_dataset.config, workers=2)  # "spawn", as on Windows
    assert parallel.issues == result.issues
    assert [r.stem for r in parallel.images] == [r.stem for r in result.images]
    assert [r.md5 for r in parallel.images] == [r.md5 for r in result.images]


def test_country_subset(synthetic_dataset: SyntheticDataset) -> None:
    subset = validate_dataset(synthetic_dataset.config, ["China_Drone"])
    assert {r.country for r in subset.images} == {"China_Drone"}
    assert subset.issues == []


# --------------------------------------------------------------------------- structure errors
def test_missing_country_folder(synthetic_dataset: SyntheticDataset) -> None:
    config = synthetic_dataset.config.model_copy(update={"countries": {"Japan": None}})
    with pytest.raises(DatasetStructureError, match="roadvision-data download"):
        validate_dataset(config)


def test_wrong_layout_lists_what_is_there(synthetic_dataset: SyntheticDataset) -> None:
    config = synthetic_dataset.config
    layout = config.layout.model_copy(update={"images": "train/JPEGImages"})
    with pytest.raises(DatasetStructureError, match=r"contains: annotations/, images/"):
        validate_dataset(config.model_copy(update={"layout": layout}), ["Czech"])


def test_empty_country_folders(tmp_path: Path, synthetic_dataset: SyntheticDataset) -> None:
    config = synthetic_dataset.config.model_copy(
        update={"raw_dir": tmp_path / "raw", "countries": {"Czech": None}}
    )
    (tmp_path / "raw" / "Czech" / "train" / "images").mkdir(parents=True)
    (tmp_path / "raw" / "Czech" / "train" / "annotations" / "xmls").mkdir(parents=True)
    with pytest.raises(DatasetStructureError, match="no images or annotations"):
        validate_dataset(config)
