from __future__ import annotations

from pathlib import Path

import pytest

from .synthetic import SyntheticDataset, build_dataset


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> SyntheticDataset:
    return build_dataset(tmp_path / "project")
