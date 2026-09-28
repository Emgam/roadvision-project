"""Shared fixtures. Tests are hermetic: they never read your real `.env` or environment."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from roadvision.utils.settings import Settings, get_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove RoadVision/MLflow variables and reset the settings cache around every test."""
    for name in list(os.environ):
        if name.startswith(("ROADVISION_", "MLFLOW_")):
            monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def settings(project_root: Path) -> Settings:
    """Settings for the real repository, ignoring any local `.env` file."""
    return Settings(project_root=project_root, _env_file=None)
