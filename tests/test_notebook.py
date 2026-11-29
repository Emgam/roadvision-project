"""The Kaggle notebook (uploaded zips): valid, output-free, in step with the commands it calls.

The Colab notebook, which pulls the dataset with DVC, is tested in test_colab_notebook.py.
"""

from __future__ import annotations

import ast
import json
import re
from argparse import ArgumentParser
from pathlib import Path

import pytest

from roadvision.data import cli as data_cli
from roadvision.training import cli as train_cli
from roadvision.training.config import load_train_config

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "train_kaggle.ipynb"


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells(notebook: dict) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def python_of(cell: str) -> str:
    """The cell with IPython shell lines (``!cmd``) replaced by ``pass``."""
    return "\n".join(
        line[: len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith("!") else line
        for line in cell.splitlines()
    )


def options(parser: ArgumentParser, command: str) -> set[str]:
    (subparsers,) = [a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction"]
    return set(subparsers.choices[command]._option_string_actions)


def test_notebook_is_valid_and_has_no_outputs(notebook: dict) -> None:
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []  # never commit results from a session
            assert cell["execution_count"] is None
    assert b"\r\n" not in NOTEBOOK.read_bytes()


def test_code_cells_are_valid_python(notebook: dict) -> None:
    for cell in code_cells(notebook):
        ast.parse(python_of(cell))


def test_training_command_uses_existing_options(notebook: dict) -> None:
    shell = [line for cell in code_cells(notebook) for line in cell.splitlines() if line.startswith("!")]  # fmt: skip
    (train,) = [line for line in shell if "roadvision.training.cli run" in line]
    used = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", train))
    assert used <= options(train_cli.build_parser(), "run")
    assert {"--config", "--device", "--workers"} <= used


def test_data_commands_use_existing_options(notebook: dict) -> None:
    calls = []
    for cell in code_cells(notebook):
        for node in ast.walk(ast.parse(python_of(cell))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sh":
                calls.append([a.value for a in node.args if isinstance(a, ast.Constant)])
    (restore,) = [c for c in calls if "roadvision.data.cli" in c]
    command = restore[restore.index("roadvision.data.cli") + 1]
    assert command == "restore"
    used = {a for a in restore if isinstance(a, str) and a.startswith("--")}
    assert used and used <= options(data_cli.build_parser(), "restore")


def test_session_option_matches_the_cli(notebook: dict) -> None:
    source = "".join(code_cells(notebook))
    assert "--session-hours" in source
    assert "--session-hours" in options(train_cli.build_parser(), "run")


def test_default_experiment_exists(notebook: dict, project_root: Path) -> None:
    (config,) = re.findall(r'^CONFIG = "([^"]+)"', "".join(code_cells(notebook)), re.M)
    assert load_train_config(Path(config), project_root).experiment.id == "A"


def test_expected_files_are_what_the_pc_commands_produce(notebook: dict) -> None:
    text = "".join("".join(c["source"]) for c in notebook["cells"])
    for name in ("rdd2022_yolo.zip", "rdd2022_yolo.zip.json", "roadvision-code.zip"):
        assert name in text
    assert "roadvision-data package" in text
    assert "git archive --format=zip --prefix=roadvision/ -o data\\export\\roadvision-code.zip HEAD" in text  # fmt: skip


def test_python_of_hosted_notebooks_is_accepted(notebook: dict, project_root: Path) -> None:
    """Colab and Kaggle choose the Python; their preinstalled PyTorch only exists for it."""
    tomllib = pytest.importorskip("tomllib")
    specifiers = pytest.importorskip("packaging.specifiers")
    pyproject = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    required = specifiers.SpecifierSet(pyproject["project"]["requires-python"])
    for python in ("3.11.9", "3.12.3", "3.13.15"):  # 3.13.15: Google Colab, October 2026
        assert python in required, python
    for python in ("3.10.14", "3.14.0"):
        assert python not in required, python
    source = "".join(code_cells(notebook))
    assert '["requires-python"]' in source  # checked before pip install, with a clear message
    assert source.index("requires-python") < source.index('"pip", "install"')
