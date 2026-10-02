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


class DataSpec(_StrictModel):
    dataset: Path = Field(description="Ultralytics dataset.yaml, relative to the project root")
    subset: SubsetSpec | None = None

    @field_serializer("dataset")
    def _posix(self, value: Path) -> str:
        # Logged as an MLflow parameter: identical on Windows, Linux and Colab.
        return value.as_posix()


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
