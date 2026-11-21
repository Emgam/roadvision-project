"""Experiment configuration: one strictly validated YAML file per training experiment.

Every value that can change a result lives in the YAML file (and is logged to MLflow);
machine-specific choices (device, dataloader workers, time budget) are command-line
options, because they do not change what the model learns.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from roadvision.utils.config import ConfigError, load_yaml
from roadvision.utils.paths import resolve_path


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class ExperimentSpec(_StrictModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$", description="short label, e.g. A")
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$", description="run folder and MLflow run name")
    description: str = Field(min_length=1)


class ModelSpec(_StrictModel):
    weights: str = Field(min_length=1, description="pretrained weights, e.g. yolo11n.pt")

    @field_validator("weights")
    @classmethod
    def _weights_file(cls, value: str) -> str:
        if not value.endswith(".pt"):
            raise ValueError(f"weights must be a .pt file, got {value!r}")
        return value


class SubsetSpec(_StrictModel):
    """A small, seeded sample of the dataset, for smoke tests."""

    train: PositiveInt
    val: PositiveInt


class SamplingSpec(_StrictModel):
    """How often each training image is drawn per epoch. Annotations are never changed.

    ``repeat_factor`` is Repeat Factor Sampling (Gupta et al., LVIS, CVPR 2019): with
    ``f(c)`` the share of training images containing class ``c``, the class repeat factor
    is ``r(c) = max(1, sqrt(threshold / f(c)))`` and an image is listed
    ``r(i) = max over its classes of r(c)`` times (capped at ``max_repeat``; the fractional
    part is a seeded, deterministic draw). Classes more frequent than ``threshold`` are not
    oversampled; background images are listed once.
    """

    strategy: Literal["none", "repeat_factor"] = "none"
    threshold: float = Field(default=0.25, gt=0, le=1)
    max_repeat: float = Field(default=3.0, ge=1, le=10)


class DataSpec(_StrictModel):
    dataset: Path = Field(description="Ultralytics dataset.yaml, relative to the project root")
    subset: SubsetSpec | None = None
    train_subset: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_]+$",
        description="development subset of the training split (a name under `subsets` in "
        "configs/data.yaml, e.g. dev50); validation and test stay complete. null = full",
    )
    tiles: Path | None = Field(
        default=None,
        description="tiled dataset folder (`tile` stage): its tiles replace the tiled images; "
        "every other image is used whole. null = no tiling",
    )
    split_protocol: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_]+$",
        description="EXPERIMENTAL alternative split (a name under `protocols` in "
        "configs/data.yaml). null = the main split",
    )
    sampling: SamplingSpec = Field(default_factory=SamplingSpec)

    @field_serializer("dataset", "tiles")
    def _posix(self, value: Path | None) -> str | None:
        # Logged as an MLflow parameter: identical on Windows, Linux and Colab.
        return value.as_posix() if value is not None else None

    @model_validator(mode="after")
    def _one_kind_of_subset(self) -> DataSpec:
        if self.subset is not None and self.train_subset is not None:
            raise ValueError("use either `subset` (smoke test) or `train_subset`, not both")
        if self.split_protocol is not None and (self.train_subset or self.tiles):
            raise ValueError(
                "`split_protocol` cannot be combined with `train_subset` or `tiles`: both "
                "are defined on the main split"
            )
        if self.subset is not None and (self.tiles or self.split_protocol):
            raise ValueError("a smoke `subset` cannot be combined with `tiles` or a protocol")
        return self

    @property
    def mode(self) -> str:
        """``full``, ``development:<subset>`` or ``smoke`` (logged as ``dataset.mode``)."""
        if self.subset is not None:
            return "smoke"
        return f"development:{self.train_subset}" if self.train_subset else "full"


class TrainSpec(_StrictModel):
    epochs: PositiveInt
    patience: PositiveInt
    imgsz: int = Field(ge=32, le=2048)
    batch: PositiveInt
    optimizer: Literal["SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp"]
    lr0: float = Field(gt=0, lt=1)
    lrf: float = Field(gt=0, le=1)
    momentum: float = Field(gt=0, lt=1)
    weight_decay: float = Field(ge=0, lt=1)
    warmup_epochs: float = Field(ge=0)
    cos_lr: bool
    close_mosaic: int = Field(ge=0)
    seed: int = Field(ge=0)
    deterministic: bool
    amp: bool
    plots: bool = True
    # Ultralytics >= 8.4.68 (pinned 8.4.213): inverse-frequency class weights in the
    # classification loss, normalised to a mean of 1.0; 0 = off (the default), 1 = full.
    cls_pw: float = Field(default=0.0, ge=0, le=1)

    @field_validator("imgsz")
    @classmethod
    def _stride_multiple(cls, value: int) -> int:
        if value % 32:
            raise ValueError(f"imgsz must be a multiple of 32, got {value}")
        return value


class AugmentationSpec(_StrictModel):
    """Ultralytics' built-in augmentation, plus its optional Albumentations pipeline."""

    hsv_h: float = Field(ge=0, le=1)
    hsv_s: float = Field(ge=0, le=1)
    hsv_v: float = Field(ge=0, le=1)
    degrees: float = Field(ge=0, le=180)
    translate: float = Field(ge=0, le=1)
    scale: float = Field(ge=0, le=1)
    shear: float = Field(ge=0, le=180)
    perspective: float = Field(ge=0, le=0.001)
    flipud: float = Field(ge=0, le=1)
    fliplr: float = Field(ge=0, le=1)
    mosaic: float = Field(ge=0, le=1)
    mixup: float = Field(ge=0, le=1)
    copy_paste: float = Field(ge=0, le=1)
    albumentations: Literal["default", "off"] = Field(
        description="default: Ultralytics' light Albumentations set (blur, CLAHE, ... at p=0.01) "
        "when the package is installed; off: disabled"
    )


class TrainConfig(_StrictModel):
    experiment: ExperimentSpec
    model: ModelSpec
    data: DataSpec
    train: TrainSpec
    augmentation: AugmentationSpec

    @model_validator(mode="after")
    def _one_rebalancing(self) -> TrainConfig:
        """Oversampling and loss weighting both correct the same imbalance: never both."""
        if self.data.sampling.strategy != "none" and self.train.cls_pw > 0:
            raise ValueError(
                "use either `data.sampling` (repeat factor sampling) or `train.cls_pw` (loss "
                "weights), not both: together they would correct the imbalance twice"
            )
        return self

    @property
    def balancing(self) -> str:
        """``none``, ``repeat_factor`` or ``cls_pw=<value>`` (logged as ``train.balancing``)."""
        if self.data.sampling.strategy != "none":
            return self.data.sampling.strategy
        return f"cls_pw={self.train.cls_pw:g}" if self.train.cls_pw > 0 else "none"

    def ultralytics_args(self) -> dict[str, Any]:
        """Keyword arguments for ``YOLO.train`` that come from this experiment file."""
        args: dict[str, Any] = self.train.model_dump()
        augmentation = self.augmentation.model_dump()
        albumentations = augmentation.pop("albumentations")
        args.update(augmentation)
        if albumentations == "off":
            args["augmentations"] = []  # empty custom pipeline replaces Ultralytics' defaults
        return args

    def flat_params(self) -> dict[str, str]:
        """``section.key -> value`` strings, the form logged as MLflow parameters."""
        flat: dict[str, str] = {}
        for section, values in self.model_dump(mode="json").items():
            for key, value in (values or {}).items():
                if isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        flat[f"{section}.{key}.{sub_key}"] = str(sub_value)
                else:
                    flat[f"{section}.{key}"] = str(value)
        return flat


def config_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_train_config(path: Path, project_root: Path) -> TrainConfig:
    """Load an experiment file; a relative path is resolved against the project root."""
    path = resolve_path(path, project_root)
    raw = load_yaml(path)
    try:
        return TrainConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid training config {path}:\n{exc}") from exc
