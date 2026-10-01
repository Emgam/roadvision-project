"""The `convert` stage end to end: selection, YOLO files, split, samples and report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from roadvision.data import cli
from roadvision.data.convert import (
    ConversionError,
    ConversionResult,
    ImageTask,
    convert_dataset,
    materialize_image,
)
from roadvision.data.dataset_report import write_conversion_report
from roadvision.data.report import write_tables
from roadvision.data.samples import (
    draw_annotations,
    make_near_duplicate_sheet,
    make_sample_grids,
    select_near_duplicate_examples,
    select_samples,
    text_color_on,
)
from roadvision.data.validate import validate_dataset
from roadvision.data.yolo import YoloBox
from roadvision.utils.config import DataConfig
from roadvision.utils.settings import get_settings

from .synthetic import SyntheticDataset

SELECTED = {
    "China_Drone_000001",
    "China_Drone_000002",
    "Czech_000001",
    "Czech_000002",
    "Czech_000003",
    "Czech_000009",
    "Czech_000010",
}


def configure(dataset: SyntheticDataset, **conversion: object) -> DataConfig:
    """Small-dataset settings: blocks of 1 image; Czech (600 px) is downscaled to 512."""
    config = dataset.config
    return config.model_copy(
        update={
            "split": config.split.model_copy(update={"block_size": 1}),
            "conversion": config.conversion.model_copy(update={"max_long_side": 512, **conversion}),
        }
    )


def validate_into_tables(config: DataConfig) -> None:
    write_tables(validate_dataset(config), Path(config.interim_dir))


@pytest.fixture
def converted(synthetic_dataset: SyntheticDataset) -> tuple[DataConfig, ConversionResult]:
    config = configure(synthetic_dataset)
    validate_into_tables(config)
    return config, convert_dataset(config)


def tree_bytes(*roots: Path) -> dict[str, bytes]:
    return {
        f"{root.name}/{p.relative_to(root).as_posix()}": p.read_bytes()
        for root in roots
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# --------------------------------------------------------------------------- selection
def test_only_usable_non_excluded_images_are_converted(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    _, result = converted
    assert {e.stem for e in result.entries} == SELECTED
    reasons = {stem: reason for _, stem, reason in result.selection.excluded}
    assert reasons["Czech_000011"] == "excluded:exif_rotated"
    assert reasons["Czech_000005"] == "unusable:image_unreadable"
    assert len(reasons) == 6


def test_objects_are_kept_or_dropped_for_the_right_reason(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    _, result = converted
    selection = result.selection
    assert selection.kept_objects == 10
    assert selection.clipped_objects == 1
    assert dict(selection.dropped_objects) == {
        "unknown_label:D43": 1,
        "duplicate_box": 1,
        "invalid:degenerate_box": 1,
        "invalid:outside_image": 1,
        "invalid:missing_bndbox": 1,
        "invalid:invalid_coordinates": 1,
        "invalid:missing_label": 1,
        "image_excluded": 4,
    }


def test_unknown_exclusion_code_is_rejected(synthetic_dataset: SyntheticDataset) -> None:
    config = configure(synthetic_dataset, exclude_image_issues=("exif_rotatd",))
    validate_into_tables(config)
    with pytest.raises(ConversionError, match="unknown codes"):
        convert_dataset(config)


def test_missing_tables_ask_for_validation(synthetic_dataset: SyntheticDataset) -> None:
    with pytest.raises(ConversionError, match="roadvision-data validate"):
        convert_dataset(configure(synthetic_dataset))


# --------------------------------------------------------------------------- written files
def label_text(config: DataConfig, result: ConversionResult, stem: str) -> str:
    (entry,) = [e for e in result.entries if e.stem == stem]
    return (Path(config.processed_dir) / entry.label).read_text(encoding="utf-8")


def test_labels_match_hand_computed_values(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    config, result = converted
    assert label_text(config, result, "China_Drone_000001") == (
        "0 0.025391 0.205078 0.011719 0.371094\n3 0.273438 0.263672 0.156250 0.136719\n"
    )
    # D20 (400, 400, 650, 590) in a 600 px image is clipped to x = 600
    assert "2 0.833333 0.825000 0.333333 0.316667\n" in label_text(config, result, "Czech_000002")
    assert label_text(config, result, "Czech_000002").count("\n") == 3  # D43 and duplicate gone
    assert label_text(config, result, "Czech_000003") == ""  # background image


def test_large_images_are_downscaled_and_small_ones_copied(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    config, result = converted
    root, raw = Path(config.processed_dir), Path(config.raw_dir)
    entries = {e.stem: e for e in result.entries}
    czech = entries["Czech_000001"]
    assert czech.resized and (czech.stored_width, czech.stored_height) == (512, 512)
    with Image.open(root / czech.image) as image:
        assert image.size == (512, 512) and image.format == "JPEG"
    drone = entries["China_Drone_000001"]
    assert not drone.resized
    source = raw / "China_Drone" / "train" / "images" / "China_Drone_000001.jpg"
    assert (root / drone.image).read_bytes() == source.read_bytes()


def test_layout_follows_the_ultralytics_convention(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    config, result = converted
    root = Path(config.processed_dir)
    for entry in result.entries:
        assert entry.image == f"images/{entry.split}/{entry.stem}.jpg"
        assert entry.label == f"labels/{entry.split}/{entry.stem}.txt"
        assert (root / entry.image).is_file() and (root / entry.label).is_file()
    data = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    assert data == {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 4,
        "names": {
            0: "longitudinal_crack",
            1: "transverse_crack",
            2: "alligator_crack",
            3: "pothole",
        },
    }  # no `path`: Ultralytics then resolves folders next to dataset.yaml


def test_manifest_lists_every_image(converted: tuple[DataConfig, ConversionResult]) -> None:
    config, result = converted
    assert len(result.entries) == 7
    with (Path(config.processed_dir) / "manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["stem"] for r in rows} == SELECTED
    by_stem = {r["stem"]: r for r in rows}
    assert by_stem["Czech_000001"]["resized"] == "true"
    assert by_stem["Czech_000001"]["group"] == by_stem["Czech_000010"]["group"]
    assert sum(int(r["n_objects"]) for r in rows) == 10


def test_identical_images_share_a_split(converted: tuple[DataConfig, ConversionResult]) -> None:
    _, result = converted
    splits = {e.stem: e.split for e in result.entries}
    assert splits["Czech_000001"] == splits["Czech_000010"]
    assert result.audit["identical_images_spanning_splits"] == 0


def test_conversion_is_deterministic_and_rebuilds_from_scratch(
    synthetic_dataset: SyntheticDataset,
) -> None:
    config = configure(synthetic_dataset)
    validate_into_tables(config)
    root = Path(config.processed_dir)
    convert_dataset(config, workers=2)  # "spawn" worker processes, as on Windows
    first = tree_bytes(root)
    stale = root / "images" / "train" / "stale.jpg"
    stale.write_bytes(b"left over from an older run")
    convert_dataset(config, workers=1)
    assert not stale.exists()
    assert tree_bytes(root) == first


def test_images_changed_since_validation_are_detected(
    synthetic_dataset: SyntheticDataset,
) -> None:
    config = configure(synthetic_dataset)
    validate_into_tables(config)
    table = Path(config.interim_dir) / "images.csv"
    text = table.read_text(encoding="utf-8")
    table.write_text(text.replace(",512,512,RGB,", ",511,512,RGB,", 1), encoding="utf-8")
    with pytest.raises(ConversionError, match="Run validation again"):
        convert_dataset(config)


def test_materialize_image_keeps_the_aspect_ratio(tmp_path: Path) -> None:
    source = tmp_path / "wide.jpg"
    Image.new("RGB", (4040, 2035), "gray").save(source, "JPEG")
    task = ImageTask(source, tmp_path / "out.jpg", (4040, 2035), 1280, 95)
    assert materialize_image(task) == (1280, 645, True)
    with Image.open(tmp_path / "out.jpg") as out:
        assert out.size == (1280, 645)
    png = tmp_path / "wide.png"
    Image.new("RGB", (1000, 500), "gray").save(png, "PNG")
    assert materialize_image(ImageTask(png, tmp_path / "o.png", (1000, 500), 320, 95)) == (
        320,
        160,
        True,
    )
    with Image.open(tmp_path / "o.png") as out:
        assert out.format == "PNG"


def test_labels_pass_ultralytics_verification(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    """Runs Ultralytics' own label checker (skipped where Ultralytics is not installed)."""
    utils = pytest.importorskip("ultralytics.data.utils")
    config, result = converted
    root = Path(config.processed_dir)
    for entry in result.entries:
        image = str(root / entry.image)
        (label,) = utils.img2label_paths([image])
        assert Path(label) == root / entry.label
        checked = utils.verify_image_label((image, label, "", False, 4, 0, 0, False))
        assert checked[0] is not None, checked[-1]  # not rejected as corrupt
        assert checked[-1] == "", checked[-1]  # no warning (e.g. duplicate labels removed)
        assert len(checked[1]) == entry.n_objects


# --------------------------------------------------------------------------- samples
def test_text_colour_contrasts_with_the_tag() -> None:
    assert text_color_on("#000000") == "#ffffff"
    assert text_color_on("#eda100") == "#000000"  # yellow tag: black text


def test_boxes_are_drawn_where_the_label_says() -> None:
    image = Image.new("RGB", (200, 100), (128, 128, 128))
    drawn = draw_annotations(image, [YoloBox(0, 0.5, 0.6, 0.5, 0.4)], {0: "D00"})
    # box spans x 50..150, y 40..80; its bottom edge is drawn in the D00 colour
    assert drawn.getpixel((100, 80)) == (0x2A, 0x78, 0xD6)
    assert drawn.getpixel((100, 60)) == (128, 128, 128)  # inside untouched
    assert image.getpixel((100, 80)) == (128, 128, 128)  # original untouched


def test_sample_selection_prefers_class_coverage(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    _, result = converted
    picked = select_samples(result.entries, 2, seed=42)
    assert set(picked) == {"China_Drone", "Czech"}
    for samples in picked.values():
        assert all(e.n_objects > 0 for e in samples)
    drone_classes = {k for e in picked["China_Drone"] for k, n in enumerate(e.class_counts) if n}
    assert drone_classes == {0, 2, 3}  # both drone images: all their classes covered
    assert select_samples(result.entries, 2, seed=42) == picked


def test_sample_grids_are_written_per_country(
    converted: tuple[DataConfig, ConversionResult], tmp_path: Path
) -> None:
    config, result = converted
    paths = make_sample_grids(config, result.root, result.entries, tmp_path / "samples")
    assert [p.name for p in paths] == ["China_Drone.jpg", "Czech.jpg"]
    with Image.open(paths[1]) as grid:
        assert grid.size == (2 * 512 + 3 * 8, 64 + 2 * 512 + 3 * 8)  # 4 Czech samples, 2x2


def test_near_duplicate_pairs_are_kept_for_inspection(
    converted: tuple[DataConfig, ConversionResult], tmp_path: Path
) -> None:
    config, result = converted
    entries = result.entries
    # Czech_000001 and Czech_000010 are byte-identical: a distance-0 candidate pair
    pairs = [
        (entries[int(i)].stem, entries[int(j)].stem, int(d)) for i, j, d in result.near_duplicates
    ]
    assert ("Czech_000001", "Czech_000010", 0) in pairs
    assert result.near_duplicates_by_distance["0"]["spanning_splits"] == 0

    examples = select_near_duplicate_examples(result.near_duplicates, entries, 6, seed=42)
    assert ("Czech_000001", "Czech_000010", 0) in [(a.stem, b.stem, d) for a, b, d in examples]
    sheet = make_near_duplicate_sheet(
        config, result.root, entries, result.near_duplicates, tmp_path / "nd.jpg"
    )
    assert sheet is not None
    with Image.open(sheet) as image:
        assert image.width == 2 * 384 + 3 * 8


def test_spanning_pairs_are_shown_first(converted: tuple[DataConfig, ConversionResult]) -> None:
    _, result = converted
    entries = result.entries
    by_stem = {e.stem: k for k, e in enumerate(entries)}
    train = [k for k, e in enumerate(entries) if e.split == "train"]
    other = [k for k, e in enumerate(entries) if e.split != "train"]
    pairs = np.array(  # the leak is closer than the same-group pair
        [[train[0], other[0], 1], [by_stem["Czech_000001"], by_stem["Czech_000010"], 3]],
        dtype=np.int64,
    )
    examples = select_near_duplicate_examples(pairs, entries, 2, seed=42)
    assert examples[0][0].split != examples[0][1].split  # the leak is listed first
    assert [d for _, _, d in examples] == [1, 3]  # then the most distant accepted pair


def test_no_candidates_means_no_sheet(
    converted: tuple[DataConfig, ConversionResult], tmp_path: Path
) -> None:
    config, result = converted
    empty = np.zeros((0, 3), dtype=np.int64)
    assert (
        make_near_duplicate_sheet(config, result.root, result.entries, empty, tmp_path / "x.jpg")
        is None
    )


# --------------------------------------------------------------------------- report
def test_report_documents_selection_split_and_leakage(
    converted: tuple[DataConfig, ConversionResult], tmp_path: Path
) -> None:
    config, result = converted
    report_dir = tmp_path / "reports" / "dataset"
    samples = make_sample_grids(config, result.root, result.entries, report_dir / "samples")
    summary = write_conversion_report(config, result, samples, report_dir)

    assert summary["selection"]["images_selected"] == 7
    assert summary["selection"]["objects_dropped"]["unknown_label"] == {"D43": 1}
    assert sum(v["images"] for v in summary["splits"].values()) == 7
    assert summary["leakage_audit"]["groups_spanning_splits"] == 0
    assert json.loads(
        (report_dir / "split_summary.json").read_text(encoding="utf-8")
    ) == json.loads(json.dumps(summary))
    readme = (report_dir / "README.md").read_text(encoding="utf-8")
    for heading in ("## Selection", "## Split", "## Leakage safeguards", "## Samples"):
        assert heading in readme
    assert "Near-duplicate candidates by dHash distance" in readme
    assert "| capture order |" in readme
    assert "![Czech](samples/Czech.jpg)" in readme
    assert "unknown label `D43`" in readme
    excluded = (report_dir / "excluded_images.csv").read_text(encoding="utf-8").splitlines()
    assert excluded[0] == "country,stem,reason" and len(excluded) == 7
    for path in report_dir.rglob("*"):
        if path.suffix in {".md", ".json", ".csv"}:
            assert b"\r\n" not in path.read_bytes(), path  # identical on Windows and Linux


# --------------------------------------------------------------------------- command line
@pytest.fixture
def project(synthetic_dataset: SyntheticDataset, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(synthetic_dataset.root))
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()
    return synthetic_dataset.root


def test_convert_command_needs_validation_first(project: Path) -> None:
    assert cli.main(["convert"]) == 2


def test_validate_then_convert_commands(project: Path) -> None:
    assert cli.main(["validate"]) == 0
    assert cli.main(["convert"]) == 0
    assert (project / "data/processed/rdd2022_yolo/dataset.yaml").is_file()
    report = project / "reports" / "dataset"
    assert {p.name for p in report.iterdir()} == {
        "README.md",
        "split_summary.json",
        "excluded_images.csv",
        "near_duplicates.jpg",
        "samples",
    }
    stale = report / "samples" / "Atlantis.jpg"
    stale.write_bytes(b"old")
    assert cli.main(["convert"]) == 0
    assert not stale.exists()


def test_every_selected_image_has_exactly_one_label(
    converted: tuple[DataConfig, ConversionResult],
) -> None:
    config, _ = converted
    root = Path(config.processed_dir)
    images = {
        p.relative_to(root / "images").with_suffix("") for p in (root / "images").rglob("*.jpg")
    }
    labels = {
        p.relative_to(root / "labels").with_suffix("") for p in (root / "labels").rglob("*.txt")
    }
    assert images == labels and len(images) == 7
