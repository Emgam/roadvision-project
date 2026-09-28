"""Runtime settings read from environment variables and an optional `.env` file.

Only machine- or run-specific values live here (log level, tracking URI, which config file
to use). Experiment definitions live in versioned YAML files under `configs/`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from roadvision.utils.paths import find_project_root, resolve_path

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LogFormat = Literal["console", "json"]


class Settings(BaseSettings):
    """Typed view of the `ROADVISION_*` and `MLFLOW_*` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="ROADVISION_",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    project_root: Path = Field(default_factory=find_project_root)
    data_config: Path = Path("configs/data.yaml")
    log_level: LogLevel = "INFO"
    log_format: LogFormat = "console"

    # Machine-specific locations and resources (e.g. a Drive folder on Colab).
    archive_dir: Path = Path("data/archives")
    num_workers: int = Field(default=0, ge=0, description="0 = automatic")

    # Standard MLflow variable names (no prefix) so the MLflow CLI and SDK see the same values.
    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db", validation_alias="MLFLOW_TRACKING_URI", min_length=1
    )
    mlflow_experiment_name: str = Field(
        default="roadvision", validation_alias="MLFLOW_EXPERIMENT_NAME", min_length=1
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("log_format", mode="before")
    @classmethod
    def _lower_format(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("project_root", mode="after")
    @classmethod
    def _absolute_root(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @property
    def data_config_path(self) -> Path:
        """Absolute path of the dataset configuration file."""
        return resolve_path(self.data_config, self.project_root)

    @property
    def archive_path(self) -> Path:
        """Absolute folder where downloaded archives are kept."""
        return resolve_path(self.archive_dir.expanduser(), self.project_root)

    @property
    def workers(self) -> int:
        """Number of worker processes: the configured value, or min(8, CPU count)."""
        return self.num_workers or min(8, os.cpu_count() or 1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process, reading `<project root>/.env` if it exists."""
    root = find_project_root()
    return Settings(project_root=root, _env_file=root / ".env")
