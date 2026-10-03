from __future__ import annotations

import importlib.metadata as metadata
import json
from pathlib import Path

import pytest

from roadvision.utils import env_check
from roadvision.utils.env_check import (
    CheckResult,
    PackageSpec,
    Status,
    check_data_config,
    check_dataset_presence,
    check_package,
    check_python,
    check_repository,
    exit_code,
    main,
    render_json,
    render_table,
)
from roadvision.utils.settings import Settings


# --------------------------------------------------------------------------- python version
@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ((3, 11, 9), Status.OK),
        ((3, 12, 4), Status.WARN),
        ((3, 13, 15), Status.WARN),  # Google Colab's runtime
        ((3, 10, 14), Status.FAIL),
        ((3, 14, 0), Status.FAIL),
    ],
)
def test_python_version_policy(version: tuple[int, int, int], expected: Status) -> None:
    assert check_python(version).status is expected


# --------------------------------------------------------------------------- packages
def _lookup(installed: dict[str, str]):  # type: ignore[no-untyped-def]
    def lookup(dist: str) -> str:
        try:
            return installed[dist]
        except KeyError as exc:
            raise metadata.PackageNotFoundError(dist) from exc

    return lookup


SPEC = PackageSpec("cv2", ("opencv-python-headless", "opencv-python"), "core")


def test_installed_package_is_ok() -> None:
    result = check_package(SPEC, _lookup({"opencv-python-headless": "4.12.0"}), lambda _: object())
    assert result.status is Status.OK
    assert "opencv-python-headless 4.12.0" in result.detail


def test_missing_package_fails() -> None:
    result = check_package(SPEC, _lookup({}), lambda _: None)
    assert result.status is Status.FAIL
    assert result.detail == "not installed"


def test_metadata_without_importable_module_fails() -> None:
    result = check_package(SPEC, _lookup({"opencv-python": "4.12.0"}), lambda _: None)
    assert result.status is Status.FAIL


def test_conflicting_distributions_warn() -> None:
    result = check_package(
        SPEC,
        _lookup({"opencv-python-headless": "4.12.0", "opencv-python": "4.10.0"}),
        lambda _: object(),
    )
    assert result.status is Status.WARN
    assert "different versions" in result.detail


def test_matching_distributions_are_ok() -> None:
    result = check_package(
        SPEC,
        _lookup({"opencv-python-headless": "4.12.0", "opencv-python": "4.12.0"}),
        lambda _: object(),
    )
    assert result.status is Status.OK


def test_real_lookup_on_an_installed_core_package() -> None:
    spec = PackageSpec("yaml", ("PyYAML",), "core")
    assert check_package(spec).status is Status.OK


# --------------------------------------------------------------------------- project checks
def test_repository_checks_warn_when_not_initialised(tmp_path: Path) -> None:
    statuses = {r.name: r.status for r in check_repository(tmp_path)}
    assert statuses == {
        "git repository": Status.WARN,
        "dvc repository": Status.WARN,
        ".env": Status.INFO,
    }


def test_repository_checks_pass_when_initialised(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".dvc").mkdir()
    (tmp_path / ".env").write_text("", encoding="utf-8")
    assert all(r.status is Status.OK for r in check_repository(tmp_path))


def test_data_config_check_reports_classes(settings: Settings) -> None:
    result, config = check_data_config(settings)
    assert result.status is Status.OK
    assert config is not None
    assert "D00->0" in result.detail and "D40->3" in result.detail


def test_data_config_check_fails_on_invalid_file(project_root: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: RDD2022\n", encoding="utf-8")
    settings = Settings(project_root=project_root, data_config=bad, _env_file=None)

    result, config = check_data_config(settings)

    assert result.status is Status.FAIL
    assert config is None


def test_dataset_presence_counts_country_folders(settings: Settings, tmp_path: Path) -> None:
    _, config = check_data_config(settings)
    assert config is not None
    config = config.model_copy(update={"raw_dir": tmp_path})

    assert check_dataset_presence(config).status is Status.INFO
    for country in config.countries:
        (tmp_path / country).mkdir()
    assert check_dataset_presence(config).status is Status.OK


# --------------------------------------------------------------------------- smoke tests
def test_smoke_tests_fail_cleanly_without_ml_stack(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If Ultralytics/MLflow are missing, the smoke tests report FAIL instead of crashing."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".")[0] in {"ultralytics", "mlflow"}:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    assert env_check.smoke_yolo(tmp_path).status is Status.FAIL
    assert env_check.smoke_mlflow().status is Status.FAIL


# --------------------------------------------------------------------------- output / exit code
RESULTS = [
    CheckResult("system", "python", Status.OK, "3.11.9"),
    CheckResult("pkg:ml", "torch", Status.FAIL, "not installed"),
]


def test_exit_code_reflects_failures() -> None:
    assert exit_code(RESULTS) == 1
    assert exit_code(RESULTS[:1]) == 0


def test_table_output_is_ascii_and_has_verdict() -> None:
    table = render_table(RESULTS)
    table.encode("ascii")  # Windows consoles: no emoji or box-drawing characters
    assert "[FAIL] pkg:ml" in table
    assert "NOT READY" in table


def test_json_output_is_valid() -> None:
    payload = json.loads(render_json(RESULTS))
    assert payload["ready"] is False
    assert payload["results"][1] == {
        "group": "pkg:ml",
        "name": "torch",
        "status": "FAIL",
        "detail": "not installed",
    }


def test_main_returns_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env_check, "run_checks", lambda smoke: RESULTS[:1])
    assert main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ready"] is True
