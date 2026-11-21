"""Strictly validated YAML configuration.

Every config file is parsed into a frozen Pydantic model with ``extra="forbid"``, so a
misspelt key, a wrong type or an inconsistent value stops the run before any work starts.
Duplicate YAML keys, which PyYAML would otherwise silently collapse, are rejected too.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from roadvision.utils.paths import resolve_path
from roadvision.utils.settings import Settings, get_settings

_IDENTIFIER = r"^[A-Za-z0-9_]+$"


class ConfigError(ValueError):
    """Raised when a configuration file is missing, unreadable or invalid."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class ClassSpec(_StrictModel):
    """One detection class, e.g. ``D00 -> 0 longitudinal_crack``."""

    id: int = Field(ge=0)
    code: str = Field(pattern=_IDENTIFIER, description="Label as written in the VOC XML")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="Machine-friendly name")
    display_name: str = Field(min_length=1)


class SourceConfig(_StrictModel):
    """Where the dataset archive is downloaded from, and how to verify it."""

    url: str = Field(pattern=r"^https?://\S+$")
    archive_name: str = Field(pattern=r"^[A-Za-z0-9._-]+$", description="local file name")
    size_bytes: PositiveInt | None = Field(default=None, description="published size")
    md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="published MD5")


class LayoutConfig(_StrictModel):
    """Relative locations of images and VOC annotations inside a country folder."""

    images: str
    annotations: str

    @field_validator("images", "annotations")
    @classmethod
    def _safe_relative(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"layout paths must be relative and stay inside the folder: {value}")
        return path.as_posix()


class ValidationConfig(_StrictModel):
    tiny_box_side_px: float = Field(gt=0)
    analysis_imgsz: tuple[int, ...] = Field(min_length=1)
    small_after_resize_px: float = Field(gt=0)

    @field_validator("analysis_imgsz")
    @classmethod
    def _valid_sizes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(size < 32 or size % 32 for size in value):
            raise ValueError(f"analysis_imgsz values must be multiples of 32 (>= 32), got {value}")
        _require_unique("analysis_imgsz", [str(v) for v in value])
        return tuple(sorted(value))


class SplitConfig(_StrictModel):
    """Train/validation/test proportions, leakage grouping and the reproducibility seed."""

    seed: int = Field(ge=0)
    train: float = Field(gt=0, lt=1)
    val: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)
    block_size: PositiveInt = Field(description="consecutive image IDs kept in one split")
    near_duplicate_max_distance: int | None = Field(
        ge=0, le=16, description="dHash bits; None disables near-duplicate grouping"
    )
    max_group_size: PositiveInt = Field(description="cap when merging near-duplicates")

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        total = self.train + self.val + self.test
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"split ratios must sum to 1.0, got {total:.6f}")
        if self.max_group_size < self.block_size:
            raise ValueError("max_group_size must be at least block_size")
        return self

    @property
    def ratios(self) -> dict[str, float]:
        return {"train": self.train, "val": self.val, "test": self.test}


class ConversionConfig(_StrictModel):
    """How validated data becomes the YOLO dataset."""

    report_dir: Path
    exclude_image_issues: tuple[str, ...] = Field(
        description="validation issue codes that exclude an image from the dataset"
    )
    max_long_side: PositiveInt | None = Field(
        description="larger images are downscaled once to this long side; None keeps originals"
    )
    jpeg_quality: int = Field(ge=70, le=100)
    samples_per_country: int = Field(ge=0, le=16)

    @field_validator("exclude_image_issues")
    @classmethod
    def _identifiers(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        bad = [code for code in value if not code.replace("_", "").isalnum()]
        if bad:
            raise ValueError(f"issue codes look like 'exif_rotated', got {bad}")
        _require_unique("exclude_image_issues", value)
        return value

    @field_validator("max_long_side")
    @classmethod
    def _multiple_of_32(cls, value: int | None) -> int | None:
        if value is not None and (value < 64 or value % 32):
            raise ValueError(f"max_long_side must be a multiple of 32 (>= 64), got {value}")
        return value


class SubsetConfig(_StrictModel):
    """A reproducible fraction of the TRAINING images (``subset`` stage, ``data/subsets``).

    Validation and test are never subsampled, so a subset is evaluated on exactly the same
    images as the full dataset.
    """

    fraction: float = Field(gt=0, lt=1, description="share of each country's training images")
    seed: int = Field(ge=0)
    strategy: Literal["rarest_class"] = Field(
        default="rarest_class",
        description="stratify each country by the rarest class present in an image",
    )


class ProtocolConfig(_StrictModel):
    """An EXPERIMENTAL alternative split (``protocols`` stage, ``data/splits/<name>``).

    Built from the same leakage groups as the main split, so no group spans two splits.
    It never replaces the main split: the converted dataset keeps its folders, and a run
    on a protocol logs its own ``dataset.split_id``.
    """

    train: float = Field(gt=0, lt=1)
    val: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)
    seed: int = Field(ge=0)

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        total = self.train + self.val + self.test
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"protocol ratios must sum to 1.0, got {total:.6f}")
        return self

    @property
    def ratios(self) -> dict[str, float]:
        return {"train": self.train, "val": self.val, "test": self.test}


class TilingConfig(_StrictModel):
    """Training-time tiling of high-resolution images (``tile`` stage).

    Tiles are cut from the RAW originals (the converted copies are already downscaled),
    after the split: every tile inherits the split and the leakage group of its image.
    """

    output_dir: Path = Field(description="tiled dataset (images, labels, manifest)")
    report_dir: Path = Field(description="committed tiling report")
    tile_size: int = Field(ge=256, le=2048, description="tile side in pixels")
    overlap: float = Field(ge=0, lt=0.5, description="minimum overlap between tiles")
    size_tolerance: float = Field(
        ge=0, le=0.25, description="an axis up to tile_size * (1 + this) stays one window"
    )
    source_scale: float = Field(gt=0, le=1, description="originals are resized by this first")
    require_small_boxes: bool = Field(
        description="tile only images holding at least one small box (see small_box_px)"
    )
    small_box_px: float = Field(gt=0, description="shorter side below this at reference_imgsz")
    reference_imgsz: int = Field(ge=32, description="whole-image size used for small_box_px")
    min_area_ratio: float = Field(
        gt=0, le=1, description="keep a cut box if this share of its area is in the tile"
    )
    min_box_px: float = Field(ge=1, description="drop cut boxes thinner than this in a tile")
    empty_tile_fraction: float = Field(
        ge=0, le=1, description="share of EMPTY training tiles kept (val/test keep all)"
    )
    seed: int = Field(ge=0)
    jpeg_quality: int = Field(ge=70, le=100)
    compare_imgsz: tuple[int, ...] = Field(
        min_length=1, description="whole-image sizes compared with tiling in the report"
    )

    @field_validator("tile_size", "reference_imgsz")
    @classmethod
    def _stride(cls, value: int) -> int:
        if value % 32:
            raise ValueError(f"must be a multiple of 32, got {value}")
        return value

    @field_validator("compare_imgsz")
    @classmethod
    def _compare_sizes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(size < 32 or size % 32 for size in value):
            raise ValueError(f"compare_imgsz values must be multiples of 32, got {value}")
        _require_unique("compare_imgsz", [str(v) for v in value])
        return tuple(sorted(value))


class DataConfig(_StrictModel):
    """Dataset definition loaded from ``configs/data.yaml``."""

    name: str = Field(min_length=1)
    source: SourceConfig
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    layout: LayoutConfig
    countries: dict[str, PositiveInt | None] = Field(
        min_length=1, description="sub-dataset name -> expected number of labelled images"
    )
    image_extensions: tuple[str, ...] = Field(min_length=1)
    classes: tuple[ClassSpec, ...] = Field(min_length=1)
    validation: ValidationConfig
    split: SplitConfig
    conversion: ConversionConfig
    # Development subsets of the training split: lists of image IDs, never copies.
    subsets_dir: Path = Path("data/subsets")
    subsets: dict[str, SubsetConfig] = Field(default_factory=dict)
    # Experimental alternative splits (e.g. 60/20/20): assignments, never copies.
    protocols_dir: Path = Path("data/splits")
    protocols: dict[str, ProtocolConfig] = Field(default_factory=dict)
    # Tiled training data for high-resolution images (None: no tiling stage).
    tiling: TilingConfig | None = None

    @field_validator("subsets", "protocols")
    @classmethod
    def _subset_names(cls, value: dict[str, Any]) -> dict[str, Any]:
        bad = [name for name in value if not name or not name.replace("_", "").isalnum()]
        if bad:
            raise ValueError(f"subset and protocol names must be letters, digits or '_': {bad}")
        return value

    @property
    def split_id(self) -> str:
        """Identifier of the main split, logged with every run (``dataset.split_id``)."""
        s = self.split
        return f"main_{s.train * 100:.0f}_{s.val * 100:.0f}_{s.test * 100:.0f}_seed{s.seed}"

    def protocol_split_id(self, name: str) -> str:
        return f"protocol_{name}_seed{self.protocols[name].seed}"

    @field_validator("countries")
    @classmethod
    def _valid_country_names(cls, value: dict[str, int | None]) -> dict[str, int | None]:
        bad = [name for name in value if not name or not name.replace("_", "").isalnum()]
        if bad:
            raise ValueError(f"country names must be letters, digits or '_', got {bad}")
        return value

    @field_validator("image_extensions")
    @classmethod
    def _normalise_extensions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalised = tuple(ext.lower() for ext in value)
        bad = [ext for ext in normalised if not ext.startswith(".") or len(ext) < 2]
        if bad:
            raise ValueError(f"image extensions must look like '.jpg', got {bad}")
        _require_unique("image_extensions", normalised)
        return normalised

    @field_validator("classes")
    @classmethod
    def _consistent_classes(cls, value: tuple[ClassSpec, ...]) -> tuple[ClassSpec, ...]:
        ids = [c.id for c in value]
        if ids != list(range(len(value))):
            raise ValueError(f"class ids must be contiguous from 0 and listed in order, got {ids}")
        _require_unique("class codes", [c.code for c in value])
        _require_unique("class names", [c.name for c in value])
        return value

    @model_validator(mode="after")
    def _separate_dirs(self) -> Self:
        dirs = {
            "raw_dir": Path(self.raw_dir),
            "interim_dir": Path(self.interim_dir),
            "processed_dir": Path(self.processed_dir),
            "reports_dir": Path(self.reports_dir),
            "conversion.report_dir": Path(self.conversion.report_dir),
            "subsets_dir": Path(self.subsets_dir),
            "protocols_dir": Path(self.protocols_dir),
        }
        if self.tiling is not None:
            dirs["tiling.output_dir"] = Path(self.tiling.output_dir)
            dirs["tiling.report_dir"] = Path(self.tiling.report_dir)
        names = list(dirs)
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                a, b = dirs[first], dirs[second]
                if a == b or a in b.parents or b in a.parents:
                    raise ValueError(
                        f"{first} and {second} must not contain each other: each stage "
                        "owns its output folder"
                    )
        return self

    # ------------------------------------------------------------------ helpers
    @property
    def country_names(self) -> tuple[str, ...]:
        return tuple(self.countries)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def class_names(self) -> dict[int, str]:
        """``{id: name}`` mapping in the format YOLO dataset files expect."""
        return {c.id: c.name for c in self.classes}

    @property
    def code_to_id(self) -> dict[str, int]:
        """``{"D00": 0, ...}`` mapping used when converting VOC labels."""
        return {c.code: c.id for c in self.classes}

    def images_dir(self, country: str) -> Path:
        return Path(self.raw_dir) / country / self.layout.images

    def annotations_dir(self, country: str) -> Path:
        return Path(self.raw_dir) / country / self.layout.annotations

    def with_root(self, root: Path) -> DataConfig:
        """Return a copy whose relative paths are anchored at `root`."""
        update: dict[str, object] = {
            key: resolve_path(getattr(self, key), root)
            for key in (
                "raw_dir", "interim_dir", "processed_dir", "reports_dir", "subsets_dir",
                "protocols_dir",
            )
        }  # fmt: skip
        report_dir = resolve_path(self.conversion.report_dir, root)
        update["conversion"] = self.conversion.model_copy(update={"report_dir": report_dir})
        if self.tiling is not None:
            update["tiling"] = self.tiling.model_copy(
                update={
                    "output_dir": resolve_path(self.tiling.output_dir, root),
                    "report_dir": resolve_path(self.tiling.report_dir, root),
                }
            )
        return self.model_copy(update=update)


def _require_unique(label: str, values: list[str] | tuple[str, ...]) -> None:
    duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate {label}: {duplicates}")


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of keeping the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        keys = [self.construct_object(key_node, deep=deep) for key_node, _ in node.value]
        duplicates = sorted(str(k) for k, count in Counter(map(str, keys)).items() if count > 1)
        if duplicates:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate keys {duplicates}", node.start_mark
            )
        return super().construct_mapping(node, deep=deep)


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file that must contain a mapping at the top level."""
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            content = yaml.load(handle, Loader=_UniqueKeyLoader)  # SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(content, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return content


def load_data_config(path: Path | None = None, *, settings: Settings | None = None) -> DataConfig:
    """Load and validate the dataset config, with paths resolved against the project root.

    Args:
        path: Config file. Defaults to ``settings.data_config_path``. A relative path is
            interpreted relative to the project root, not the working directory.
        settings: Settings to use. Defaults to :func:`get_settings`.
    """
    settings = settings or get_settings()
    config_path = (
        settings.data_config_path if path is None else resolve_path(path, settings.project_root)
    )
    raw = load_yaml(config_path)
    try:
        config = DataConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid dataset config {config_path}:\n{exc}") from exc
    return config.with_root(settings.project_root)
