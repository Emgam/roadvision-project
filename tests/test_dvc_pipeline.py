"""dvc.yaml must stay consistent with configs/data.yaml and the source tree.

DVC itself is not needed: the pipeline file is plain YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from roadvision.utils.config import DataConfig, load_yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pipeline() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


@pytest.fixture(scope="module")
def config() -> DataConfig:
    return DataConfig.model_validate(load_yaml(ROOT / "configs" / "data.yaml"))


def _paths(entries: list[Any]) -> list[str]:
    return [next(iter(e)) if isinstance(e, dict) else e for e in entries]


def test_stage_outputs_match_configured_folders(
    pipeline: dict[str, Any], config: DataConfig
) -> None:
    assert _paths(pipeline["download"]["outs"]) == [Path(config.raw_dir).as_posix()]
    assert _paths(pipeline["validate"]["outs"]) == [
        Path(config.interim_dir).as_posix(),
        Path(config.reports_dir).as_posix(),
    ]
    assert Path(config.raw_dir).as_posix() in pipeline["validate"]["deps"]
    assert _paths(pipeline["convert"]["outs"]) == [
        Path(config.processed_dir).as_posix(),
        Path(config.conversion.report_dir).as_posix(),
    ]
    assert {Path(config.raw_dir).as_posix(), Path(config.interim_dir).as_posix()} <= set(
        pipeline["convert"]["deps"]
    )


def test_reports_are_git_tracked_not_cached(pipeline: dict[str, Any]) -> None:
    assert pipeline["validate"]["outs"][1] == {"reports/data": {"cache": False}}
    assert pipeline["convert"]["outs"][1] == {"reports/dataset": {"cache": False}}


def test_split_settings_only_rerun_the_conversion(pipeline: dict[str, Any]) -> None:
    def params(stage: str) -> set[str]:
        return {
            key for entry in pipeline[stage]["params"] for keys in entry.values() for key in keys
        }

    assert {"split", "conversion"} <= params("convert")
    assert not {"split", "conversion"} & (params("download") | params("validate"))


def test_ultralytics_label_caches_are_ignored_by_dvc() -> None:
    patterns = (ROOT / ".dvcignore").read_text(encoding="utf-8").splitlines()
    assert "*.cache" in patterns


def test_code_dependencies_exist(pipeline: dict[str, Any]) -> None:
    for stage in pipeline.values():
        for dep in stage["deps"]:
            if dep.startswith("src/"):
                assert (ROOT / dep).is_file(), dep


def test_params_exist_in_the_config(pipeline: dict[str, Any]) -> None:
    raw = load_yaml(ROOT / "configs" / "data.yaml")
    for stage in pipeline.values():
        for entry in stage["params"]:
            ((file, keys),) = entry.items()
            assert file == "configs/data.yaml"
            assert set(keys) <= set(raw), set(keys) - set(raw)


def test_every_data_module_is_a_dependency(pipeline: dict[str, Any]) -> None:
    """A code change in the data package must invalidate the stage that runs it."""
    listed = {d for stage in pipeline.values() for d in stage["deps"]}
    modules = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "src" / "roadvision" / "data").glob("*.py")
        if p.name not in {"__init__.py", "cli.py", "package.py"}  # package: on demand, not a stage
    }
    assert modules <= listed, modules - listed
