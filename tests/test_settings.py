from __future__ import annotations

import re
import stat
from pathlib import Path

import pytest
from pydantic import ValidationError

from roadvision.serve.settings import ServeSettings
from roadvision.utils.paths import (
    PROJECT_ROOT_ENV,
    ProjectRootNotFoundError,
    find_project_root,
    remove_tree,
    rename_with_retry,
    resolve_path,
    write_text_lf,
)
from roadvision.utils.settings import Settings, get_settings


def test_defaults(settings: Settings, project_root: Path) -> None:
    assert settings.project_root == project_root
    assert settings.log_level == "INFO"
    assert settings.log_format == "console"
    assert settings.data_config_path == project_root / "configs" / "data.yaml"
    assert settings.mlflow_tracking_uri is None
    assert settings.runs_path == project_root / "runs"
    assert settings.mlflow_path == project_root / "mlflow"
    assert settings.mlflow_mirror_path is None
    assert settings.mlflow_experiment_name == "roadvision"


def test_prefixed_environment_variables_override_defaults(
    monkeypatch: pytest.MonkeyPatch, project_root: Path
) -> None:
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", " debug ")
    monkeypatch.setenv("ROADVISION_LOG_FORMAT", "JSON")
    monkeypatch.setenv("ROADVISION_DATA_CONFIG", "configs/other.yaml")

    settings = Settings(project_root=project_root, _env_file=None)

    assert settings.log_level == "DEBUG"
    assert settings.log_format == "json"
    assert settings.data_config_path == project_root / "configs" / "other.yaml"


def test_mlflow_variables_use_standard_unprefixed_names(
    monkeypatch: pytest.MonkeyPatch, project_root: Path
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "rdd-yolo11")

    settings = Settings(project_root=project_root, _env_file=None)

    assert settings.mlflow_tracking_uri == "http://localhost:5000"
    assert settings.mlflow_experiment_name == "rdd-yolo11"


def test_invalid_log_level_is_rejected(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> None:
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "LOUD")
    with pytest.raises(ValidationError):
        Settings(project_root=project_root, _env_file=None)


def test_env_file_is_read(tmp_path: Path, project_root: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "ROADVISION_LOG_LEVEL=WARNING\nMLFLOW_TRACKING_URI=http://mlflow:5000\nUNRELATED=1\n",
        encoding="utf-8",
    )

    settings = Settings(project_root=project_root, _env_file=env_file)

    assert settings.log_level == "WARNING"
    assert settings.mlflow_tracking_uri == "http://mlflow:5000"


def test_real_environment_wins_over_env_file(
    tmp_path: Path, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("ROADVISION_LOG_LEVEL=WARNING\n", encoding="utf-8")
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "ERROR")

    assert Settings(project_root=project_root, _env_file=env_file).log_level == "ERROR"


def test_settings_are_frozen(settings: Settings) -> None:
    with pytest.raises(ValidationError):
        settings.log_level = "DEBUG"  # type: ignore[misc]


def test_env_example_is_valid_and_in_sync(project_root: Path) -> None:
    """Every variable documented in .env.example must be one Settings actually reads."""
    example = project_root / ".env.example"
    documented = {
        line.split("=", 1)[0].lstrip("# ").strip()
        for line in example.read_text(encoding="utf-8").splitlines()
        if "=" in line and line.lstrip("# ").split("=", 1)[0].strip().isupper()
    }
    known = {
        field.validation_alias or f"ROADVISION_{name.upper()}"
        for name, field in Settings.model_fields.items()
    }
    serve = {f"ROADVISION_SERVE_{name.upper()}" for name in ServeSettings.model_fields}
    compose_text = (project_root / "docker-compose.yml").read_text(encoding="utf-8")
    compose = set(re.findall(r"\$\{(\w+)", compose_text))

    unknown = documented - known - serve - compose
    assert not unknown, f"unknown variables in .env.example: {unknown}"
    assert (
        compose <= documented
    ), f"compose variables missing from .env.example: {compose - documented}"
    Settings(project_root=project_root, _env_file=example)  # parses without error
    ServeSettings(_env_file=example)  # type: ignore[call-arg]


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


# --------------------------------------------------------------------------- project root
def test_find_project_root_from_nested_directory(project_root: Path) -> None:
    assert find_project_root(project_root / "src" / "roadvision" / "utils") == project_root


def test_project_root_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(tmp_path))

    assert find_project_root() == tmp_path.resolve()


def test_invalid_project_root_override_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(tmp_path))
    with pytest.raises(ProjectRootNotFoundError):
        find_project_root()


def test_resolve_path_keeps_absolute_paths(tmp_path: Path) -> None:
    absolute = tmp_path / "x.yaml"
    assert resolve_path(absolute, Path("/elsewhere")) == absolute
    assert resolve_path(Path("x.yaml"), tmp_path) == tmp_path / "x.yaml"


def test_remove_tree_handles_read_only_content(tmp_path: Path) -> None:
    """DVC marks cached files read-only; re-extraction must still be able to delete them."""
    folder = tmp_path / "raw" / "Czech"
    folder.mkdir(parents=True)
    (folder / "a.jpg").write_bytes(b"x")
    (folder / "a.jpg").chmod(stat.S_IREAD)
    folder.chmod(stat.S_IREAD | stat.S_IEXEC)  # read-only directory: plain rmtree fails on Linux

    remove_tree(tmp_path / "raw")

    assert not (tmp_path / "raw").exists()
    remove_tree(tmp_path / "raw")  # absent folder: no error


def test_rename_retries_while_files_are_locked(tmp_path: Path) -> None:
    """Windows: antivirus or Explorer briefly locks fresh files, renaming fails meanwhile."""
    calls: list[int] = []
    waits: list[float] = []

    def flaky_rename(source: Path, target: Path) -> None:
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("[WinError 5] Access is denied")
        source.rename(target)

    (tmp_path / "a").mkdir()
    rename_with_retry(tmp_path / "a", tmp_path / "b", sleep=waits.append, rename=flaky_rename)

    assert (tmp_path / "b").is_dir() and len(calls) == 3
    assert waits == [0.25, 0.5]


def test_rename_gives_up_after_the_last_attempt(tmp_path: Path) -> None:
    def locked(source: Path, target: Path) -> None:
        raise PermissionError("[WinError 5] Access is denied")

    with pytest.raises(PermissionError):
        rename_with_retry(
            tmp_path / "a", tmp_path / "b", attempts=4, sleep=lambda _: None, rename=locked
        )


def test_generated_text_uses_unix_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "report.md"
    write_text_lf(path, "line 1\nline 2\n")
    assert path.read_bytes() == b"line 1\nline 2\n"


@pytest.mark.parametrize(
    ("uri", "remote"),
    [
        ("http://localhost:5000", "http://localhost:5000"),
        ("https://mlflow.example.org", "https://mlflow.example.org"),
        ("sqlite:///mlflow.db", None),  # local files: use ROADVISION_MLFLOW_DIR instead
        (None, None),
    ],
)
def test_only_server_uris_count_as_remote_tracking(
    monkeypatch: pytest.MonkeyPatch, project_root: Path, uri: str | None, remote: str | None
) -> None:
    if uri is not None:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    assert Settings(project_root=project_root, _env_file=None).remote_tracking_uri == remote


def test_training_locations_can_point_outside_the_project(
    monkeypatch: pytest.MonkeyPatch, project_root: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("ROADVISION_RUNS_DIR", str(tmp_path / "drive" / "runs"))
    monkeypatch.setenv("ROADVISION_MLFLOW_MIRROR", str(tmp_path / "drive" / "mlflow"))
    settings = Settings(project_root=project_root, _env_file=None)
    assert settings.runs_path == tmp_path / "drive" / "runs"
    assert settings.mlflow_mirror_path == tmp_path / "drive" / "mlflow"
