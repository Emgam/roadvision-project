"""Tiling: window geometry, box cutting, accounting of every box, leakage, files on disk."""

from __future__ import annotations

import csv
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from roadvision.data import cli
from roadvision.data.analysis import Box, LabelledImage, read_dataset
from roadvision.data.convert import MANIFEST_COLUMNS
from roadvision.data.tiling import (
    TilingError,
    Window,
    axis_windows,
    box_size_report,
    build_tiles,
    cut_box,
    image_windows,
    keep_empty,
    plan_image,
    write_report,
)
from roadvision.data.verify import manifest_checks
from roadvision.utils.config import DataConfig, TilingConfig, load_yaml
from roadvision.utils.settings import get_settings

REPO = Path(__file__).resolve().parents[2]
COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]


def tiling_config(**overrides: Any) -> TilingConfig:
    values: dict[str, Any] = {
        "output_dir": "data/processed/tiles",
        "report_dir": "reports/tiling",
        "tile_size": 512,
        "overlap": 0.2,
        "size_tolerance": 0.05,
        "source_scale": 0.5,
        "require_small_boxes": False,
        "small_box_px": 8,
        "reference_imgsz": 640,
        "min_area_ratio": 0.2,
        "min_box_px": 2,
        "empty_tile_fraction": 0.0,
        "seed": 42,
        "jpeg_quality": 95,
        "compare_imgsz": [640, 960],
    }
    values.update(overrides)
    return TilingConfig.model_validate(values)


def labelled(width: int, height: int, boxes: list[tuple[int, float, float, float, float]], split: str = "train", stem: str = "Norway_000001") -> LabelledImage:  # fmt: skip
    return LabelledImage(
        split, "Norway", stem, f"images/{split}/{stem}.jpg", f"labels/{split}/{stem}.txt",
        stem, width, height, tuple(Box(*b) for b in boxes),
    )  # fmt: skip


# --------------------------------------------------------------------------- geometry
@pytest.mark.parametrize("length", [513, 600, 1000, 1200, 2020, 4040])
def test_windows_cover_the_axis_with_the_minimum_overlap(length: int) -> None:
    windows = axis_windows(length, 512, 0.2, 0.05)
    assert windows[0][0] == 0 and windows[-1][1] == length
    if len(windows) == 1:
        assert length <= 512 * 1.05
        return
    assert all(end - start == 512 for start, end in windows)
    for (s0, e0), (s1, _) in itertools.pairwise(windows):
        assert s1 > s0, "strictly increasing"
        assert e0 - s1 >= 0.2 * 512 - 1, "neighbours overlap by at least 20% (1 px rounding)"


def test_small_and_slightly_larger_images_stay_one_window() -> None:
    assert axis_windows(300, 512, 0.2, 0.05) == [(0, 300)]
    assert axis_windows(537, 512, 0.2, 0.05) == [(0, 537)]  # within 5%: no near-copy tile
    assert len(axis_windows(538, 512, 0.2, 0.05)) == 2


def test_norway_geometry_at_the_repository_settings() -> None:
    config = DataConfig.model_validate(load_yaml(REPO / "configs" / "data.yaml")).tiling
    assert config is not None
    for width, height, tiles in ((4040, 2035, 3), (3643, 2041, 2), (3650, 2044, 2)):
        sw, sh = round(width * config.source_scale), round(height * config.source_scale)
        assert len(image_windows(sw, sh, config)) == tiles
    japan = round(1080 * config.source_scale)  # Japan's largest images: never tiled
    assert len(image_windows(japan, japan, config)) == 1


# --------------------------------------------------------------------------- box cutting
WINDOW = Window(100, 100, 612, 612)


def test_a_box_inside_the_tile_is_copied_and_renormalised() -> None:
    cut = cut_box(3, (200.0, 300.0, 264.0, 332.0), WINDOW, 0.2, 2)
    assert cut is not None and cut.whole and not cut.dropped and cut.box is not None
    assert cut.box.class_id == 3
    assert cut.box.x_center == pytest.approx((232 - 100) / 512)
    assert cut.box.y_center == pytest.approx((316 - 100) / 512)
    assert cut.box.width == pytest.approx(64 / 512)
    assert cut.box.height == pytest.approx(32 / 512)


def test_a_cut_box_is_clipped_to_the_tile_when_enough_is_visible() -> None:
    cut = cut_box(1, (580.0, 200.0, 660.0, 240.0), WINDOW, 0.2, 2)  # 32 of 80 px inside
    assert cut is not None and not cut.whole and cut.box is not None
    x0 = (cut.box.x_center - cut.box.width / 2) * 512 + 100
    x1 = (cut.box.x_center + cut.box.width / 2) * 512 + 100
    assert (x0, x1) == pytest.approx((580, 612))
    assert cut.box.x_center - cut.box.width / 2 >= 0 and cut.box.x_center + cut.box.width / 2 <= 1


def test_too_small_a_visible_part_is_dropped_and_reported() -> None:
    dropped = cut_box(1, (600.0, 200.0, 700.0, 240.0), WINDOW, 0.2, 2)  # 12% visible
    assert dropped is not None and dropped.dropped and dropped.box is None
    sliver = cut_box(1, (611.0, 200.0, 613.0, 900.0), WINDOW, 0.2, 2)  # 1 px thick
    assert sliver is not None and sliver.dropped
    assert cut_box(1, (700.0, 700.0, 720.0, 720.0), WINDOW, 0.2, 2) is None  # elsewhere


# --------------------------------------------------------------------------- planning
def test_every_box_is_accounted_for_and_overlap_keeps_border_boxes_whole() -> None:
    rng = np.random.default_rng(0)
    boxes = []
    for _ in range(200):
        w, h = rng.uniform(0.005, 0.08, size=2)
        cx, cy = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
        boxes.append((int(rng.integers(0, 4)), cx, cy, w, h))
    boxes.append((2, 0.5, 0.5, 0.9, 0.2))  # wider than a tile: can only be kept cut
    plan = plan_image(labelled(2400, 1200, boxes), tiling_config())
    assert plan.tiled and plan.scaled == (1200, 600) and len(plan.tiles) == 6
    assert plan.complete + plan.cut_only + len(plan.lost) == len(boxes)
    # boxes smaller than the overlap (>= 102 px) always fit whole in some tile
    assert plan.complete == 200 and plan.cut_only == 1 and not plan.lost
    classes = Counter(b.class_id for t in plan.tiles for b in t.boxes)
    assert set(classes) <= {0, 1, 2, 3}
    for tile in plan.tiles:
        for b in tile.boxes:
            assert b.x_center - b.width / 2 + 1e-9 >= 0 and b.x_center + b.width / 2 <= 1 + 1e-9
            assert b.y_center - b.height / 2 + 1e-9 >= 0 and b.y_center + b.height / 2 <= 1 + 1e-9
            assert b.width > 0 and b.height > 0


def test_small_images_are_used_whole() -> None:
    plan = plan_image(labelled(600, 600, [(0, 0.5, 0.5, 0.1, 0.1)]), tiling_config())
    assert not plan.tiled and plan.reason == "fits_one_window" and not plan.tiles


def test_selective_tiling_requires_a_small_box_when_asked() -> None:
    config = tiling_config(require_small_boxes=True, small_box_px=8, reference_imgsz=640)
    large = plan_image(labelled(2400, 1200, [(0, 0.5, 0.5, 0.2, 0.2)]), config)
    assert not large.tiled and large.reason == "no_small_box"
    # 0.004 * 1200 px = 4.8 px tall at full size, 1.3 px at 640: small
    small = plan_image(labelled(2400, 1200, [(0, 0.5, 0.5, 0.2, 0.004)]), config)
    assert small.tiled


def test_empty_training_tiles_are_capped_but_validation_keeps_all() -> None:
    boxes = [(0, 0.1, 0.1, 0.02, 0.02)]  # only the top-left tile has an object
    train = plan_image(labelled(2400, 1200, boxes), tiling_config(empty_tile_fraction=0.0))
    assert len(train.kept_tiles) == 1 and train.empty_dropped == 5
    val = plan_image(labelled(2400, 1200, boxes, split="val"), tiling_config())
    assert len(val.kept_tiles) == 6 and val.empty_dropped == 0
    everything = plan_image(labelled(2400, 1200, boxes), tiling_config(empty_tile_fraction=1.0))
    assert len(everything.kept_tiles) == 6


def test_an_empty_tile_hiding_a_dropped_part_is_never_kept() -> None:
    # scaled 1200x600; x windows 0/344/688. The box spans x 480-690, y 10-40: the first
    # tile sees 15% of it (dropped), the second all of it, the third 1% (dropped).
    box = (1, 585 / 1200, 25 / 600, 210 / 1200, 30 / 600)
    plan = plan_image(labelled(2400, 1200, [box]), tiling_config(empty_tile_fraction=1.0))
    hiding = [t for t in plan.tiles if not t.boxes and t.dropped]
    assert len(hiding) == 2 and not any(t.keep for t in hiding)
    assert plan.complete == 1
    kept_empty = [t for t in plan.kept_tiles if not t.boxes]
    assert all(not t.dropped for t in kept_empty) and len(kept_empty) == 3


def test_the_empty_tile_draw_is_seeded_and_close_to_the_fraction() -> None:
    config = tiling_config(empty_tile_fraction=0.1)
    draws = [keep_empty(f"Norway_{i:06d}__x00000_y00000", config) for i in range(5000)]
    assert draws == [keep_empty(f"Norway_{i:06d}__x00000_y00000", config) for i in range(5000)]
    assert 0.08 < sum(draws) / len(draws) < 0.12


# --------------------------------------------------------------------------- end to end
def _draw(width: int, height: int, boxes: list[tuple[int, float, float, float, float]]) -> Image.Image:  # fmt: skip
    pixels = np.full((height, width, 3), 128, dtype=np.uint8)
    for class_id, cx, cy, w, h in boxes:
        x0, x1 = round((cx - w / 2) * width), round((cx + w / 2) * width)
        y0, y1 = round((cy - h / 2) * height), round((cy + h / 2) * height)
        pixels[y0:y1, x0:x1] = COLOURS[class_id]
    return Image.fromarray(pixels)


def make_project(root: Path) -> DataConfig:
    """Converted dataset + raw originals: 2 large images per split, 2 small train images."""
    rng = np.random.default_rng(1)
    processed, raw = root / "data/processed/rdd2022_yolo", root / "data/raw/RDD2022"
    rows = []
    specs = [(s, f"Norway_{s}_{i}", 2400, 1200) for s in ("train", "val", "test") for i in range(2)]
    specs += [("train", f"Japan_train_{i}", 600, 600) for i in range(2)]
    for split, stem, width, height in specs:
        country = stem.split("_")[0]
        boxes = []
        for _ in range(6):
            w, h = rng.uniform(0.03, 0.08), rng.uniform(0.04, 0.1)
            boxes.append((int(rng.integers(0, 4)), rng.uniform(w, 1 - w), rng.uniform(h, 1 - h), w, h))  # fmt: skip
        source = raw / country / "train/images" / f"{stem}.jpg"
        source.parent.mkdir(parents=True, exist_ok=True)
        _draw(width, height, boxes).save(source, "JPEG", quality=98)
        image, label = f"images/{split}/{stem}.jpg", f"labels/{split}/{stem}.txt"
        for path in (processed / image, processed / label):
            path.parent.mkdir(parents=True, exist_ok=True)
        (processed / image).write_bytes(b"converted copy, not used by tiling")
        (processed / label).write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes)
        )
        rows.append([split, country, stem, image, label, f"g_{stem}", width, height, width, height, "false", len(boxes)])  # fmt: skip
    with (processed / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(rows)
    (processed / "dataset.yaml").write_text("train: images/train\nnames: {0: a}\n")
    raw_config = load_yaml(REPO / "configs" / "data.yaml")
    raw_config["tiling"] = tiling_config(empty_tile_fraction=0.5).model_dump(mode="json")
    raw_config["tiling"]["output_dir"] = "data/processed/rdd2022_tiles512"
    return DataConfig.model_validate(raw_config).with_root(root)


@pytest.fixture
def project(tmp_path: Path) -> DataConfig:
    return make_project(tmp_path)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_tile_stage_writes_consistent_tiles_and_labels(project: DataConfig) -> None:
    summary = build_tiles(project)
    out = Path(project.tiling.output_dir)  # type: ignore[union-attr]
    tiles, problems = read_dataset(out, project.num_classes)
    assert not problems, "every tile label is valid and matches the manifest"
    assert tiles and summary["tiles"] == len(tiles)
    sources = {r["stem"]: r for r in _rows(out / "sources.csv")}
    assert {s for s, r in sources.items() if r["tiled"] == "true"} == {
        s for s in sources if s.startswith("Norway")
    }
    assert sources["Japan_train_0"]["reason"] == "fits_one_window"
    for row in _rows(out / "manifest.csv"):
        source = sources[row["source_stem"]]
        assert row["split"] == source["split"], "a tile never leaves its image's split"
        assert row["group"] == source["group"]
        with Image.open(out / row["image"]) as tile:
            assert tile.size == (int(row["width"]), int(row["height"]))
    checks = {c.name: c for c in manifest_checks(out, {})}
    assert all(c.status != "fail" for c in checks.values()), checks


def test_tile_pixels_line_up_with_their_labels(project: DataConfig) -> None:
    build_tiles(project)
    out = Path(project.tiling.output_dir)  # type: ignore[union-attr]
    tiles, _ = read_dataset(out, project.num_classes)
    checked = 0
    for tile in tiles:
        with Image.open(out / tile.image) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
        for box in tile.boxes:
            x, y = round(box.cx * tile.width), round(box.cy * tile.height)
            colour = np.array(COLOURS[box.class_id])
            centre = pixels[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].reshape(-1, 3)
            # overlapping boxes can paint over each other; most centres show their colour
            checked += int(np.abs(centre.mean(axis=0) - colour).max() < 40)
    total = sum(len(t.boxes) for t in tiles)
    assert total and checked / total > 0.8


def test_val_and_test_keep_every_window_but_train_drops_empty_ones(project: DataConfig) -> None:
    summary = build_tiles(project)
    for split in ("val", "test"):
        counts = summary["splits"][split]
        assert counts["tiles_kept"] == counts["windows"] and counts["empty_tiles_dropped"] == 0
    for counts in summary["splits"].values():
        assert counts["boxes"] == counts["boxes_complete"] + counts["boxes_cut_only"] + counts["boxes_lost"]  # fmt: skip


def test_missing_originals_fail_loudly(project: DataConfig) -> None:
    next(Path(project.raw_dir).rglob("Norway_val_0.jpg")).unlink()
    with pytest.raises(TilingError, match="dvc pull download"):
        build_tiles(project)


def test_tiling_is_deterministic(project: DataConfig) -> None:
    build_tiles(project)
    out = Path(project.tiling.output_dir)  # type: ignore[union-attr]
    first = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    build_tiles(project)
    second = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert first == second


def test_report_compares_whole_image_sizes_with_tiles(project: DataConfig) -> None:
    summary = build_tiles(project)
    comparison = summary["box_size_comparison"]
    assert set(comparison) == {"whole_640", "whole_960", "tiled_512"}
    norway = {k: v["by_country"]["Norway"]["shorter_side_px"]["p50"] for k, v in comparison.items()}
    assert norway["whole_640"] < norway["whole_960"] < norway["tiled_512"]
    readme = write_report(summary, project)
    text = readme.read_text(encoding="utf-8")
    assert "Tiles per split" in text and "tiled_512" in text
    only_sizes = box_size_report(project)  # no raw images needed
    written = json.loads((readme.parent / "box_sizes.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(only_sizes)) == written, "tile and tile-report agree"


def test_cli_tile_and_tile_report(project: DataConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(project.processed_dir).parents[2]
    (root / "configs").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    config_dict = project.model_dump(mode="json")
    for key in ("raw_dir", "interim_dir", "processed_dir", "reports_dir", "subsets_dir", "protocols_dir"):  # fmt: skip
        config_dict[key] = Path(config_dict[key]).relative_to(root).as_posix()
    config_dict["conversion"]["report_dir"] = "reports/dataset"
    config_dict["tiling"]["output_dir"] = "data/processed/rdd2022_tiles512"
    config_dict["tiling"]["report_dir"] = "reports/tiling"
    import yaml

    (root / "configs" / "data.yaml").write_text(yaml.safe_dump(config_dict))
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(root))
    get_settings.cache_clear()
    try:
        assert cli.main(["tile-report"]) == 0
        report = json.loads((root / "reports/tiling/box_sizes.json").read_text())
        assert "tiled_512" in report["box_size_comparison"]
        assert cli.main(["tile"]) == 0
        assert (root / "reports/tiling/README.md").is_file()
        assert (root / "data/processed/rdd2022_tiles512/manifest.csv").is_file()
    finally:
        get_settings.cache_clear()


def test_tiles_are_verified_against_the_dataset_they_were_cut_from(project: DataConfig) -> None:
    from roadvision.data.verify import verify_tiles

    build_tiles(project)
    out, dataset = Path(project.tiling.output_dir), Path(project.processed_dir)  # type: ignore[union-attr]
    checks = {c.name: c for c in verify_tiles(out, dataset, dataset.parents[2], archive=None, quick=True)}  # fmt: skip
    assert checks["tiles: source"].status == "ok"
    assert checks["tiles: splits and leakage"].status == "ok"
    manifest = dataset / "manifest.csv"
    manifest.write_text(manifest.read_text() + "\n")
    checks = {c.name: c for c in verify_tiles(out, dataset, dataset.parents[2], archive=None, quick=True)}  # fmt: skip
    assert checks["tiles: source"].status == "fail"


def test_reports_hold_no_machine_paths(project: DataConfig) -> None:
    from roadvision.utils.handoff import scan

    summary = build_tiles(project)
    readme = write_report(summary, project)
    root = Path(project.processed_dir).parents[2]
    files = [
        readme.parent / "summary.json",
        readme.parent / "box_sizes.json",
        Path(project.tiling.output_dir) / "summary.json",  # type: ignore[union-attr]
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert str(root) not in text and json.dumps(str(root))[1:-1] not in text, path
    assert summary["settings"]["output_dataset"] == "rdd2022_tiles512"
    assert "output_dir" not in summary["settings"] and "report_dir" not in summary["settings"]
    relative = [p.relative_to(root).as_posix() for p in files]
    assert scan(root, relative, max_file_mb=5) == []
