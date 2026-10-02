from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from roadvision.training.train import STATE_FILE, TrainingResult, TrainOptions, run_training
from roadvision.utils.settings import Settings

from .builders import YoloProject, build_yolo_project, write_train_config
from .fakes import FakeStore, World, json_resumable


@dataclass
class Harness:
    """One project + fake Ultralytics + fake tracking store, and helpers to run training."""

    project: YoloProject
    world: World
    store: FakeStore
    config: Path

    def settings(self, **values: Any) -> Settings:
        return Settings(project_root=self.project.root, _env_file=None, **values)

    def run(
        self,
        options: TrainOptions | None = None,
        config: Path | None = None,
        settings: Settings | None = None,
        tracker_factory: Any = None,
    ) -> TrainingResult:
        return run_training(
            config or self.config,
            settings or self.settings(),
            options or TrainOptions(device="cpu", workers=0),
            model_factory=self.world.factory,
            tracker_factory=tracker_factory or self.store.open,
            resumable=json_resumable,
        )

    @property
    def run_dir(self) -> Path:
        return self.project.runs / "test_run"

    def state(self) -> dict[str, Any]:
        return json.loads((self.run_dir / STATE_FILE).read_text(encoding="utf-8"))


@pytest.fixture
def project(tmp_path: Path) -> YoloProject:
    return build_yolo_project(tmp_path / "project")


@pytest.fixture
def harness(project: YoloProject) -> Harness:
    return Harness(project, World(), FakeStore(), write_train_config(project))
