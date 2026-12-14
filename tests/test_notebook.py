"""The Kaggle notebook: valid, output-free, in step with the commands it calls, and its logic.

Kaggle cannot reach the Google Drive DVC remote: the dataset files of `dvc.lock` and the run
folders + MLflow copy come in as Kaggle inputs. The Colab notebook is tested in
test_colab_notebook.py.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import re
import shutil
from argparse import ArgumentParser
from pathlib import Path

import pytest
import yaml

from roadvision.data import cli as data_cli
from roadvision.training import cli as train_cli
from roadvision.training.config import load_train_config
from roadvision.training.train import RunState
from roadvision.utils.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "train_kaggle.ipynb"


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells(notebook: dict) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def section(notebook: dict, number: int) -> str:
    (cell,) = [c for c in code_cells(notebook) if c.startswith(f"# ---- {number}. ")]
    return cell


def python_of(cell: str) -> str:
    """The cell with IPython shell lines (``!cmd``) replaced by ``pass``."""
    return "\n".join(
        line[: len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith("!") else line
        for line in cell.splitlines()
    )


def options(parser: ArgumentParser, command: str) -> set[str]:
    (subparsers,) = [a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction"]
    return set(subparsers.choices[command]._option_string_actions)


def command_calls(notebook: dict) -> list[list[object]]:
    """Arguments of every ``sh(...)``/``call(...)`` (constants as values, others as ``<?>``)."""
    calls = []
    for cell in code_cells(notebook):
        for node in ast.walk(ast.parse(python_of(cell))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("sh", "call"):
                calls.append([a.value if isinstance(a, ast.Constant) else "<?>" for a in node.args])
    return calls


# --------------------------------------------------------------------------- static checks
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
    shell = [line.strip() for cell in code_cells(notebook) for line in cell.splitlines() if line.strip().startswith("!")]  # fmt: skip
    (train,) = [line for line in shell if "roadvision.training.cli run" in line]
    used = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", train))
    run_options = options(train_cli.build_parser(), "run")
    assert {"--config", "--device", "--workers", "--batch"} <= used <= run_options
    source = "".join(code_cells(notebook))
    for option in ("--session-hours", "--max-hours", "--cache"):
        assert f'f"{option} {{' in source and option in run_options, option
    assert re.search(r"^SESSION_HOURS = 11\b", source, re.M), "pause before Kaggle's 12 hours"


def test_project_commands_use_existing_options(notebook: dict) -> None:
    parsers = {"roadvision.data.cli": data_cli.build_parser(), "roadvision.training.cli": train_cli.build_parser()}  # fmt: skip
    seen = set()
    for call in command_calls(notebook):
        module = next((m for m in parsers if m in call), None)
        if module is None:
            continue
        command = call[call.index(module) + 1]
        used = {a for a in call if isinstance(a, str) and a.startswith("--")}
        assert used <= options(parsers[module], command), (command, used)
        seen.add(command)
    assert {"restore", "verify", "inspect", "checkpoint", "show"} <= seen
    evaluate = section(notebook, 11)
    assert '"roadvision.training.cli", "evaluate", "--config", CONFIG, "--device", "0"]' in evaluate
    assert {"--config", "--device", "--batch"} <= options(train_cli.build_parser(), "evaluate")


def test_default_experiment_is_e3_and_e2_can_still_be_chosen(notebook: dict) -> None:
    source = "".join(code_cells(notebook))
    (config,) = re.findall(r'^CONFIG = "([^"]+)"', source, re.M)
    e3 = load_train_config(Path(config), ROOT)
    assert e3.experiment.name == "colab_E3_yolo11n_dev50_tiles1024" and e3.data.tiles is not None
    assert "colab_E2_yolo11n_dev50_640_continue.yaml" in source
    e2 = load_train_config(Path("configs/train/colab_E2_yolo11n_dev50_640_continue.yaml"), ROOT)
    start = Path(e2.model.weights).parent.name  # E2 starts from E1's best.pt
    assert (ROOT / "configs" / "train" / f"{start}.yaml").is_file()


def test_settings_and_resume_use_the_project(notebook: dict) -> None:
    source = "".join(code_cells(notebook))
    names = set(re.findall(r'os\.environ\["ROADVISION_([A-Z_]+)"\]', source))
    assert names == {"RUNS_DIR", "MLFLOW_DIR", "MLFLOW_MIRROR"}
    assert {n.lower() for n in names} <= set(Settings.model_fields)
    assert "git_commit" in {f.name for f in dataclasses.fields(RunState)}
    assert source.index('"git", "fetch"') < source.index("started_on") < source.index('"pip", "install"')  # fmt: skip
    assert source.index('["requires-python"]') < source.index('"pip", "install"')
    assert '"--force", "--detach"' in section(notebook, 4)  # untracked pointers never block it


def test_no_secret_is_asked_for_or_stored(notebook: dict) -> None:
    text = "".join("".join(c["source"]) for c in notebook["cells"])
    for forbidden in ("userdata.get", "GITHUB_TOKEN", "ghp_", "password=", "api_key", "kaggle.json", "KAGGLE_KEY"):  # fmt: skip
        assert forbidden not in text, forbidden


def test_the_hand_back_commands_exist(notebook: dict) -> None:
    cell = section(notebook, 13)
    assert "roadvision-train checkpoint --config {CONFIG}" in cell
    assert "--config" in options(train_cli.build_parser(), "checkpoint")
    assert "dvc push models/checkpoints/{EXPERIMENT}.dvc" in cell


# --------------------------------------------------------------------------- inputs
def write_run(runs: Path, name: str, status: str, epochs: int, sessions: int = 1) -> Path:
    run = runs / name
    (run / "weights").mkdir(parents=True)
    state = {"status": status, "epochs_done": epochs, "sessions": sessions}
    (run / "roadvision_run.json").write_text(json.dumps(state))
    (run / "weights" / "last.pt").write_text(f"{name} after {epochs}")
    return run


def write_mirror(folder: Path, generation: int) -> None:
    folder.mkdir(parents=True)
    (folder / "mlflow.db").write_text(f"push {generation}")
    (folder / "sync.json").write_text(json.dumps({"generation": generation}))


def run_inputs_cell(notebook: dict, inputs: Path, work: Path) -> dict:
    import os

    scope = {"os": os, "json": json, "shutil": shutil, "Path": Path, "INPUT": inputs, "WORK": work}
    exec(compile(section(notebook, 3), "inputs_cell", "exec"), scope)
    return scope


def state_of(run: Path) -> dict:
    return json.loads((run / "roadvision_run.json").read_text())


def test_each_run_and_the_mlflow_copy_come_from_the_input_that_got_furthest(notebook: dict, tmp_path: Path) -> None:  # fmt: skip
    inputs, work = tmp_path / "input", tmp_path / "working"
    dataset = inputs / "roadvision-rdd2022-yolo"
    dataset.mkdir(parents=True)
    (dataset / "rdd2022_yolo.zip.json").write_text("{}")
    upload = inputs / "roadvision-state" / "roadvision"  # Kaggle unpacked the uploaded zip
    write_run(upload / "runs", "colab_E1_yolo11n_dev50_640", "finished", 30, 2)
    write_run(upload / "runs", "colab_E2_yolo11n_dev50_640_continue", "running", 5)
    write_mirror(upload / "mlflow", 40)
    earlier = inputs / "train-kaggle-output"  # the output of the previous Kaggle session
    write_run(earlier / "runs", "colab_E2_yolo11n_dev50_640_continue", "running", 12, 2)
    write_mirror(earlier / "mlflow", 52)

    scope = run_inputs_cell(notebook, inputs, work)
    assert scope["DATA_IN"] == dataset
    assert state_of(work / "runs" / "colab_E2_yolo11n_dev50_640_continue")["epochs_done"] == 12
    assert state_of(work / "runs" / "colab_E1_yolo11n_dev50_640")["status"] == "finished"
    assert (work / "mlflow" / "mlflow.db").read_text() == "push 52"

    # Later in the same session this machine's own copies are ahead: they are kept.
    e2 = work / "runs" / "colab_E2_yolo11n_dev50_640_continue"
    (e2 / "roadvision_run.json").write_text(json.dumps({"status": "running", "epochs_done": 15, "sessions": 3}))  # fmt: skip
    (work / "mlflow" / "sync.json").write_text(json.dumps({"generation": 60}))
    run_inputs_cell(notebook, inputs, work)
    assert state_of(e2)["epochs_done"] == 15
    assert json.loads((work / "mlflow" / "sync.json").read_text())["generation"] == 60


def test_without_the_dataset_input_it_says_what_to_add(notebook: dict, tmp_path: Path) -> None:
    (tmp_path / "input").mkdir()
    with pytest.raises(FileNotFoundError, match="add the dataset input"):
        run_inputs_cell(notebook, tmp_path / "input", tmp_path / "working")


# --------------------------------------------------------------------------- dataset
def run_dataset_cell(notebook: dict, tmp_path: Path, data_in: Path, manifests: list[Path], tiles_in: Path | None = None, tiles: str | None = None) -> list:  # fmt: skip
    code = tmp_path / "code"
    code.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "dvc.lock", code / "dvc.lock")
    calls: list = []
    scope = {"yaml": yaml, "hashlib": hashlib, "shutil": shutil, "Path": Path, "PY": "python",
             "CODE_DIR": code, "DATA_IN": data_in, "TILES_IN": tiles_in, "CONFIG": "c.yaml",
             "CFG": {"data": {"tiles": tiles} if tiles else {}},
             "found": {"manifest.csv": manifests}, "sh": lambda *c, **k: calls.append(c)}  # fmt: skip
    exec(compile(section(notebook, 6), "dataset_cell", "exec"), scope)
    return calls


def locked(name: str) -> str:
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))
    stage = "package_tiles" if "tiles" in name else "package"
    (md5,) = [o["md5"] for o in lock["stages"][stage]["outs"] if Path(o["path"]).name == name]
    return md5


def fake_package_files(folder: Path, monkeypatch: pytest.MonkeyPatch, dataset: str = "rdd2022_yolo") -> None:  # fmt: skip
    """The sidecar and checksum list, with hashlib reporting the MD5 that dvc.lock records."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in (f"{dataset}.zip.json", f"{dataset}.files.md5"):
        (folder / name).write_text(name)
    real_md5 = hashlib.md5

    class Md5:
        def __init__(self, data: bytes = b"") -> None:
            self.data = data

        def hexdigest(self) -> str:
            text = self.data.decode(errors="replace")
            return locked(text) if text.startswith("rdd2022_") else real_md5(self.data).hexdigest()  # fmt: skip

    monkeypatch.setattr(hashlib, "md5", Md5)


def test_package_files_must_match_dvc_lock(notebook: dict, tmp_path: Path) -> None:
    data_in = tmp_path / "in"
    data_in.mkdir()
    (data_in / "rdd2022_yolo.zip.json").write_text("an older version")
    (data_in / "rdd2022_yolo.files.md5").write_text("an older version")
    with pytest.raises(RuntimeError, match=r"dvc\.lock says"):
        run_dataset_cell(notebook, tmp_path, data_in, [])


def test_a_kept_zip_is_restored_against_its_dvc_lock_md5(notebook: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    data_in = tmp_path / "in"
    fake_package_files(data_in, monkeypatch)
    (data_in / "rdd2022_yolo.zip").write_text("zip")
    calls = run_dataset_cell(notebook, tmp_path, data_in, [])
    restore = [c for c in calls if "restore" in c]
    assert restore == [("python", "-m", "roadvision.data.cli", "restore", "--archive", data_in / "rdd2022_yolo.zip", "--md5", locked("rdd2022_yolo.zip"))]  # fmt: skip
    assert ("python", "-m", "roadvision.data.cli", "verify") in calls  # every file's MD5
    assert (tmp_path / "code/data/export/rdd2022_yolo.files.md5").is_file()


def test_an_unpacked_upload_is_copied_then_every_file_checked(notebook: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    data_in = tmp_path / "in"
    fake_package_files(data_in, monkeypatch)
    unpacked = data_in / "rdd2022_yolo"
    (unpacked / "images").mkdir(parents=True)
    (unpacked / "dataset.yaml").write_text("path: .")
    (unpacked / "manifest.csv").write_text("split,stem\n")
    calls = run_dataset_cell(notebook, tmp_path, data_in, [unpacked / "manifest.csv"])
    assert (tmp_path / "code/data/processed/rdd2022_yolo/dataset.yaml").is_file()
    assert not [c for c in calls if "restore" in c]
    assert ("python", "-m", "roadvision.data.cli", "verify") in calls
    calls = run_dataset_cell(notebook, tmp_path, data_in, [unpacked / "manifest.csv"])
    assert ("python", "-m", "roadvision.data.cli", "verify", "--quick") in calls  # already here


def unpacked(folder: Path, tiles: bool) -> Path:
    (folder / "images").mkdir(parents=True)
    (folder / "dataset.yaml").write_text("path: .")
    (folder / "manifest.csv").write_text("split,stem\n")
    if tiles:
        (folder / "sources.csv").write_text("tile,source\n")
    return folder / "manifest.csv"


def test_e3_brings_the_tiles_too_each_checked_against_dvc_lock(notebook: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    data_in, tiles_in = tmp_path / "in", tmp_path / "tiles_in"
    fake_package_files(data_in, monkeypatch)
    fake_package_files(tiles_in, monkeypatch, "rdd2022_tiles1024")
    manifests = [unpacked(tiles_in / "rdd2022_tiles1024", tiles=True), unpacked(data_in / "rdd2022_yolo", tiles=False)]  # fmt: skip
    calls = run_dataset_cell(notebook, tmp_path, data_in, manifests, tiles_in, "data/processed/rdd2022_tiles1024")  # fmt: skip
    processed = tmp_path / "code/data/processed"
    assert not (processed / "rdd2022_yolo/sources.csv").exists(), "the dataset, not the tiles"
    assert (processed / "rdd2022_tiles1024/sources.csv").is_file()
    assert (tmp_path / "code/data/export/rdd2022_tiles1024.files.md5").is_file()
    assert ("python", "-m", "roadvision.data.cli", "verify") in calls
    assert ("python", "-m", "roadvision.data.cli", "verify", "--tiles") in calls
    assert {"--tiles", "--quick"} <= options(data_cli.build_parser(), "verify")


def test_e3_without_the_tiles_input_says_what_to_add(notebook: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    data_in = tmp_path / "in"
    fake_package_files(data_in, monkeypatch)
    manifests = [unpacked(data_in / "rdd2022_yolo", tiles=False)]
    with pytest.raises(FileNotFoundError, match="add the input"):
        run_dataset_cell(notebook, tmp_path, data_in, manifests, None, "data/processed/rdd2022_tiles1024")  # fmt: skip
