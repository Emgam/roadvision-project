from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from roadvision.utils.config import ConfigError, DataConfig, load_data_config, load_yaml
from roadvision.utils.settings import Settings


@pytest.fixture
def base_config(project_root: Path) -> dict[str, Any]:
    """The committed dataset config as a plain dict, to mutate in negative tests."""
    return load_yaml(project_root / "configs" / "data.yaml")


def write_config(tmp_path: Path, content: object) -> Path:
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- committed config
def test_repository_config_is_valid(settings: Settings) -> None:
    config = load_data_config(settings=settings)

    assert config.name == "RDD2022"
    assert config.num_classes == 4
    assert config.code_to_id == {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
    assert config.class_names == {
        0: "longitudinal_crack",
        1: "transverse_crack",
        2: "alligator_crack",
        3: "pothole",
    }
    assert set(config.countries) == {
        "China_Drone",
        "China_MotorBike",
        "Czech",
        "India",
        "Japan",
        "Norway",
        "United_States",
    }


def test_paths_are_resolved_against_project_root(settings: Settings) -> None:
    config = load_data_config(settings=settings)

    assert config.raw_dir == settings.project_root / "data" / "raw" / "RDD2022"
    assert config.processed_dir.is_absolute()
    assert settings.project_root in config.processed_dir.parents


def test_config_is_immutable(settings: Settings) -> None:
    config = load_data_config(settings=settings)
    with pytest.raises(ValidationError):
        config.name = "other"  # type: ignore[misc]


def test_relative_config_path_is_resolved_from_root_not_cwd(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_data_config(Path("configs/data.yaml"), settings=settings)
    assert config.num_classes == 4


# --------------------------------------------------------------------------- invalid configs
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda c: c.update(unexpected_key=1), "Extra inputs are not permitted"),
        (lambda c: c["split"].update(train=0.7), "must sum to 1.0"),
        (lambda c: c["split"].update(val=0), "greater than 0"),
        (lambda c: c["classes"][1].update(id=5), "contiguous from 0"),
        (lambda c: c["classes"][1].update(code="D00"), "duplicate class codes"),
        (lambda c: c["classes"][1].update(name="longitudinal_crack"), "duplicate class names"),
        (lambda c: c["classes"][0].update(name="Bad Name"), "should match pattern"),
        (lambda c: c.update(countries={}), "at least 1 item"),
        (lambda c: c["countries"].update({"Bad Name": 3}), "country names must be"),
        (lambda c: c["countries"].update(Japan=0), "greater than 0"),
        (lambda c: c.update(image_extensions=["jpg"]), "must look like '.jpg'"),
        (lambda c: c.update(processed_dir=c["raw_dir"] + "/yolo"), "must not contain each other"),
        (lambda c: c.update(reports_dir=c["interim_dir"]), "must not contain each other"),
        (lambda c: c["source"].update(archive_name="../evil.zip"), "should match pattern"),
        (lambda c: c["source"].update(url="ftp://x"), "should match pattern"),
        (lambda c: c["source"].update(md5="not-a-checksum"), "should match pattern"),
        (lambda c: c["source"].update(size_bytes=0), "greater than 0"),
        (lambda c: c["layout"].update(images="../outside"), "stay inside"),
        (lambda c: c["validation"].update(analysis_imgsz=[640, 650]), "multiples of 32"),
        (lambda c: c["split"].update(block_size=0), "greater than 0"),
        (lambda c: c["split"].update(block_size=10, max_group_size=5), "at least block_size"),
        (lambda c: c["split"].update(near_duplicate_max_distance=20), "less than or equal to 16"),
        (lambda c: c["conversion"].update(max_long_side=1000), "multiple of 32"),
        (lambda c: c["conversion"].update(jpeg_quality=101), "less than or equal to 100"),
        (lambda c: c["conversion"].update(exclude_image_issues=["exif rotated"]), "issue codes"),
        (lambda c: c["conversion"].update(report_dir="data/processed/rdd2022_yolo/r"), "contain"),
    ],
    ids=[
        "unknown-key",
        "split-sum",
        "split-zero",
        "class-id-gap",
        "duplicate-code",
        "duplicate-name",
        "bad-name",
        "no-countries",
        "bad-country-name",
        "zero-expected-count",
        "bad-extension",
        "processed-inside-raw",
        "reports-equals-interim",
        "archive-name-with-path",
        "non-http-url",
        "bad-md5",
        "zero-size",
        "layout-escapes-folder",
        "imgsz-not-multiple-of-32",
        "zero-block",
        "group-smaller-than-block",
        "near-duplicate-threshold-too-high",
        "max-long-side-not-multiple-of-32",
        "jpeg-quality-over-100",
        "bad-issue-code",
        "report-inside-dataset",
    ],
)
def test_invalid_config_is_rejected(
    base_config: dict[str, Any],
    settings: Settings,
    tmp_path: Path,
    mutation: Any,
    message: str,
) -> None:
    mutation(base_config)
    path = write_config(tmp_path, base_config)

    with pytest.raises(ConfigError, match=message):
        load_data_config(path, settings=settings)


def test_duplicate_yaml_keys_are_rejected(
    project_root: Path, settings: Settings, tmp_path: Path
) -> None:
    """PyYAML silently keeps the last duplicate key; the loader must refuse instead."""
    text = (project_root / "configs" / "data.yaml").read_text(encoding="utf-8")
    path = tmp_path / "data.yaml"
    path.write_text(text.replace("  Japan: 10506\n", "  Japan: 10506\n  Japan: 1\n"), "utf-8")
    with pytest.raises(ConfigError, match="duplicate keys"):
        load_data_config(path, settings=settings)


def test_source_urls_and_country_folders(settings: Settings) -> None:
    config = load_data_config(settings=settings)
    assert config.source.url.startswith("https://")
    assert config.source.size_bytes and config.source.md5 and len(config.source.md5) == 32
    assert config.images_dir("Czech") == config.raw_dir / "Czech" / "train" / "images"
    assert config.annotations_dir("Czech").parts[-3:] == ("train", "annotations", "xmls")
    assert sum(config.countries.values()) == 38_385  # labelled images in the RDD2022 paper


def test_extensions_are_normalised_to_lowercase(base_config: dict[str, Any]) -> None:
    base_config["image_extensions"] = [".JPG", ".Png"]
    config = DataConfig.model_validate(base_config)
    assert config.image_extensions == (".jpg", ".png")


def test_missing_file_raises_config_error(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_data_config(tmp_path / "missing.yaml", settings=settings)


def test_non_mapping_yaml_raises_config_error(settings: Settings, tmp_path: Path) -> None:
    path = write_config(tmp_path, ["a", "list"])
    with pytest.raises(ConfigError, match="mapping"):
        load_data_config(path, settings=settings)


def test_malformed_yaml_raises_config_error(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_data_config(path, settings=settings)
