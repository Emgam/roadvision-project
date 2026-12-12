"""The Colab notebook: DVC pull, existing commands only, outputs on Drive, no secrets."""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from argparse import ArgumentParser
from pathlib import Path

import pytest

from roadvision import gpu
from roadvision.training import cli as train_cli
from roadvision.training.config import load_train_config
from roadvision.training.train import RunState
from roadvision.utils import env_check
from roadvision.utils.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "train_colab.ipynb"


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells(notebook: dict) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def python_of(cell: str) -> str:
    return "\n".join(
        line[: len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith("!") else line
        for line in cell.splitlines()
    )


def sh_calls(notebook: dict) -> list[list[object]]:
    """Arguments of every ``sh(...)`` call (constants as values, names as ``<name>``)."""
    calls = []
    for cell in code_cells(notebook):
        for node in ast.walk(ast.parse(python_of(cell))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sh":
                args: list[object] = []
                for a in node.args:
                    if isinstance(a, ast.Constant):
                        args.append(a.value)
                    elif isinstance(a, ast.Starred):
                        args.append("<starred>")
                    else:
                        args.append(f"<{ast.unparse(a)}>")
                calls.append(args)
    return calls


def options(parser: ArgumentParser, command: str | None = None) -> set[str]:
    if command is None:
        return set(parser._option_string_actions)
    (subparsers,) = [a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction"]
    return set(subparsers.choices[command]._option_string_actions)


def test_notebook_is_valid_output_free_and_needs_a_gpu(notebook: dict) -> None:
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    assert b"\r\n" not in NOTEBOOK.read_bytes()
    source = "".join(code_cells(notebook))
    assert "torch.cuda.is_available()" in source
    for cell in code_cells(notebook):
        ast.parse(python_of(cell))


def test_dataset_comes_from_the_dvc_remote(notebook: dict) -> None:
    calls = sh_calls(notebook)
    remote = [c for c in calls if c[:3] == ["dvc", "remote", "add"]]
    assert remote and {"--local", "--default"} <= set(remote[0]), "per machine, never committed"
    assert [c for c in calls if c[:4] == ["<PY>", "-m", "roadvision.gpu", "pull"]] == [
        ["<PY>", "-m", "roadvision.gpu", "pull", "<starred>"]
    ]
    assert "--tiles" in options(gpu.build_parser(), "pull")
    source = "".join(code_cells(notebook))
    assert '["--tiles"] if TILES else []' in source, "tiles pulled only for tiled experiments"
    assert "rdd2022_yolo.zip" not in source, "no uploaded dataset zip: DVC only"


def test_training_uses_the_existing_command_and_options(notebook: dict) -> None:
    shell = [line for cell in code_cells(notebook) for line in cell.splitlines() if line.startswith("!")]  # fmt: skip
    (train,) = [line for line in shell if "roadvision.training.cli run" in line]
    used = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", train))
    assert {"--config", "--device", "--workers"} <= used <= options(train_cli.build_parser(), "run")
    assert "--session-hours" in "".join(code_cells(notebook))
    assert "--session-hours" in options(train_cli.build_parser(), "run")


def test_evaluation_and_checkpoint_use_existing_commands(notebook: dict) -> None:
    parser = train_cli.build_parser()
    for command in ("evaluate", "checkpoint"):
        (call,) = [c for c in sh_calls(notebook) if c[:4] == ["<PY>", "-m", "roadvision.training.cli", command]]  # fmt: skip
        used = {a for a in call if isinstance(a, str) and a.startswith("--")}
        assert used and used <= options(parser, command), command
    calls = sh_calls(notebook)
    assert ["dvc", "add", "<folder>"] in calls
    assert ["dvc", "push", "<f'{folder}.dvc'>"] in calls
    assert ["<PY>", "-m", "roadvision.utils.env_check", "--train"] in calls
    assert '"--train"' in Path(env_check.__file__).read_text(encoding="utf-8")


def test_outputs_use_the_existing_settings(notebook: dict) -> None:
    source = "".join(code_cells(notebook))
    names = set(re.findall(r'os\.environ\["ROADVISION_([A-Z_]+)"\]', source))
    assert names == {"RUNS_DIR", "MLFLOW_DIR", "MLFLOW_MIRROR"}
    assert {n.lower() for n in names} <= set(Settings.model_fields)


def test_a_resumed_run_goes_back_to_its_commit(notebook: dict) -> None:
    source = "".join(code_cells(notebook))
    assert '.get("git_commit", "")' in source
    assert "git_commit" in {f.name for f in dataclasses.fields(RunState)}
    assert source.index('"git", "fetch"') < source.index("started_on") < source.index('"pip", "install"')  # fmt: skip


def test_default_experiment_exists(notebook: dict) -> None:
    (config,) = re.findall(r'^CONFIG = "([^"]+)"', "".join(code_cells(notebook)), re.M)
    assert load_train_config(Path(config), ROOT).experiment.name == "E1_yolo11n_640_rfs"


def test_python_is_checked_before_installing(notebook: dict) -> None:
    source = "".join(code_cells(notebook))
    assert source.index('["requires-python"]') < source.index('"pip", "install"')
    assert '"-c", "constraints/train.txt"' in source


def test_no_secret_is_asked_for_or_stored(notebook: dict) -> None:
    text = "".join("".join(c["source"]) for c in notebook["cells"])
    for forbidden in ("userdata.get", "GITHUB_TOKEN", "ghp_", "password=", "api_key", "kaggle.json"):  # fmt: skip
        assert forbidden not in text, forbidden
    (url,) = re.findall(r'^REPO_URL = "([^"]+)"', "".join(code_cells(notebook)), re.M)
    assert url.startswith("https://github.com/") and "@" not in url


# --------------------------------------------------------------------------- account changes
def dataset_cell(notebook: dict) -> str:
    (cell,) = [c for c in code_cells(notebook) if "roadvision.gpu" in c]
    return cell


def run_dataset_cell(notebook: dict, remote: Path, config: str) -> tuple[dict, list]:
    import os

    import yaml

    calls: list = []
    scope = {
        "yaml": yaml, "os": os, "Path": Path, "CODE_DIR": ROOT, "CONFIG": config,
        "REMOTE_DIR": remote, "PY": "python", "sh": lambda *c, **k: calls.append(c),
    }  # fmt: skip
    exec(compile(dataset_cell(notebook), "dataset_cell", "exec"), scope)
    return scope, calls


def lock_outs(*stages: str) -> list[str]:
    import yaml

    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))["stages"]
    return [out["md5"] for stage in stages for out in lock[stage]["outs"]]


def store(remote: Path, md5: str) -> None:
    path = remote / "files" / "md5" / md5[:2] / md5[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


E1 = "configs/train/E1_yolo11n_640_rfs.yaml"
E4 = "configs/train/E4_yolo11n_tiles1024_rfs.yaml"


def test_a_folder_without_the_data_is_reported_before_dvc_pull(notebook: dict, tmp_path: Path) -> None:  # fmt: skip
    remote = tmp_path / "roadvision-dvc"  # e.g. the new account's own, empty folder
    remote.mkdir()
    with pytest.raises(RuntimeError, match="not the DVC remote your PC pushed to") as error:
        run_dataset_cell(notebook, remote, E1)
    for md5 in lock_outs("package"):
        assert md5 in str(error.value)
    with pytest.raises(RuntimeError) as tiles_error:
        run_dataset_cell(notebook, remote, E4)
    assert all(md5 in str(tiles_error.value) for md5 in lock_outs("package", "package_tiles"))


def test_the_real_remote_is_pulled_and_its_write_access_detected(notebook: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    remote = tmp_path / "roadvision-dvc"
    for md5 in lock_outs("package"):
        store(remote, md5)
    scope, calls = run_dataset_cell(notebook, remote, E1)
    assert scope["CAN_PUSH"] is True
    assert ("dvc", "remote", "add", "--local", "--force", "--default", "gdrive", remote) in calls
    assert ("python", "-m", "roadvision.gpu", "pull") in calls
    assert not list(remote.glob(".roadvision-write-test-*")), "the probe is removed"

    real = Path.write_text

    def read_only(self: Path, *args: object, **kwargs: object) -> int:
        if self.name.startswith(".roadvision-write-test-"):
            raise PermissionError("read-only (Viewer)")
        return real(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "write_text", read_only)
    scope, calls = run_dataset_cell(notebook, remote, E1)
    assert scope["CAN_PUSH"] is False, "Viewer access: train, but do not push"
    assert ("python", "-m", "roadvision.gpu", "pull") in calls


def test_legacy_remote_layout_is_accepted(notebook: dict, tmp_path: Path) -> None:
    remote = tmp_path / "roadvision-dvc"
    for md5 in lock_outs("package"):
        path = remote / md5[:2] / md5[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    scope, _ = run_dataset_cell(notebook, remote, E1)
    assert "CAN_PUSH" in scope


def test_drive_can_be_remounted_with_another_account(notebook: dict) -> None:
    source = "".join(code_cells(notebook))
    assert re.search(r"^REMOUNT_DRIVE = False", source, re.M)
    assert 'drive.mount("/content/drive", force_remount=REMOUNT_DRIVE)' in source
    assert "drive.flush_and_unmount()" in source
    assert "REMOTE_DIR.is_symlink()" in source, "a shortcut to a shared folder is followed"


def test_the_model_is_pushed_only_with_write_access(notebook: dict) -> None:
    (cell,) = [c for c in code_cells(notebook) if '"checkpoint"' in c]
    assert cell.index("if CAN_PUSH:") < cell.index('sh("dvc", "push"')
    text = "".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown")
    assert "Using a different Google account" in text and "Editor" in text
