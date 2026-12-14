"""The Colab notebook: DVC pull, existing commands only, outputs on Drive, no secrets."""

from __future__ import annotations

import ast
import dataclasses
import json
import re
import shutil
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
    """Arguments of every ``sh(...)``/``call(...)`` (constants as values, names as ``<name>``)."""
    calls = []
    for cell in code_cells(notebook):
        for node in ast.walk(ast.parse(python_of(cell))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("sh", "call"):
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
        ["<PY>", "-m", "roadvision.gpu", "pull", "--if-needed", "<starred>"]
    ]
    assert {"--tiles", "--if-needed"} <= options(gpu.build_parser(), "pull")
    source = "".join(code_cells(notebook))
    assert '["--tiles"] if TILES else []' in source, "tiles pulled only for tiled experiments"
    assert "rdd2022_yolo.zip" not in source, "no uploaded dataset zip: DVC only"


def test_training_uses_the_existing_command_and_options(notebook: dict) -> None:
    shell = [line.strip() for cell in code_cells(notebook) for line in cell.splitlines() if line.strip().startswith("!")]  # fmt: skip
    (train,) = [line for line in shell if "roadvision.training.cli run" in line]
    used = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", train))
    run_options = options(train_cli.build_parser(), "run")
    assert {"--config", "--device", "--workers", "--batch"} <= used <= run_options
    source = "".join(code_cells(notebook))
    for option in ("--session-hours", "--max-hours", "--cache"):  # passed through EXTRA
        assert f'f"{option} {{' in source and option in run_options, option


def test_evaluation_and_checkpoint_use_existing_commands(notebook: dict) -> None:
    parser = train_cli.build_parser()
    evaluate = section(notebook, 13)
    assert '"roadvision.training.cli", "evaluate", "--config", CONFIG, "--device", "0"]' in evaluate
    assert '"--batch", eval_batch' in evaluate
    assert {"--config", "--device", "--batch"} <= options(parser, "evaluate")
    for command in ("checkpoint", "show"):
        found = [c for c in sh_calls(notebook) if c[:4] == ["<PY>", "-m", "roadvision.training.cli", command]]  # fmt: skip
        assert found, command
        for call in found:
            used = {a for a in call if isinstance(a, str) and a.startswith("--")}
            assert used and used <= options(parser, command), command
    (inspect,) = [c for c in sh_calls(notebook) if c[:4] == ["<PY>", "-m", "roadvision.data.cli", "inspect"]]  # fmt: skip
    assert {"--subset", "--json"} <= set(inspect) <= {*inspect[:4], "--subset", "--json", "<SUBSET>", "<reports / f'{SUBSET}_inspection.json'>"}  # fmt: skip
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
    assert load_train_config(Path(config), ROOT).experiment.name == "colab_E1_yolo11n_dev50_640"
    text = "".join("".join(c["source"]) for c in notebook["cells"])
    for name in ("colab_E1_yolo11n_dev50_640", "colab_E2_yolo11n_dev50_640_continue", "colab_E3_yolo11n_dev50_tiles1024"):  # fmt: skip
        assert f"configs/train/{name}.yaml" in text
        load_train_config(Path(f"configs/train/{name}.yaml"), ROOT)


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
def section(notebook: dict, number: int) -> str:
    (cell,) = [c for c in code_cells(notebook) if c.startswith(f"# ---- {number}. ")]
    return cell


def dataset_cell(notebook: dict) -> str:
    return section(notebook, 6) + "\n" + section(notebook, 7)


def run_dataset_cell(notebook: dict, remote: Path, config: str) -> tuple[dict, list]:
    import os
    from types import SimpleNamespace

    import yaml

    shutil = SimpleNamespace(disk_usage=lambda path: SimpleNamespace(free=60e9))  # no /content here
    calls: list = []
    scope = {
        "yaml": yaml, "os": os, "shutil": shutil, "Path": Path, "CODE_DIR": ROOT,
        "CFG": yaml.safe_load((ROOT / config).read_text(encoding="utf-8")), "FULL_VERIFY": False,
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


E1 = "configs/train/colab_E1_yolo11n_dev50_640.yaml"
E4 = "configs/train/colab_E3_yolo11n_dev50_tiles1024.yaml"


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
    assert ("python", "-m", "roadvision.gpu", "pull", "--if-needed") in calls
    assert not list(remote.glob(".roadvision-write-test-*")), "the probe is removed"

    real = Path.write_text

    def read_only(self: Path, *args: object, **kwargs: object) -> int:
        if self.name.startswith(".roadvision-write-test-"):
            raise PermissionError("read-only (Viewer)")
        return real(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "write_text", read_only)
    scope, calls = run_dataset_cell(notebook, remote, E1)
    assert scope["CAN_PUSH"] is False, "Viewer access: train, but do not push"
    assert ("python", "-m", "roadvision.gpu", "pull", "--if-needed") in calls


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
    cell = section(notebook, 14)
    assert cell.index("if CAN_PUSH:") < cell.index('sh("dvc", "push"')
    text = "".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown")
    assert "Google Drive for desktop uses on your PC" in text and "Editor" in text


# --------------------------------------------------------------------------- time-boxed run
def test_out_of_memory_halves_the_batch_until_min_batch(notebook: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    cell = section(notebook, 11)
    (line,) = [x for x in cell.splitlines() if x.strip().startswith("!")]
    assert "--batch {batch}" in line and "echo $? > /tmp/roadvision_exit" in line
    exit_file = tmp_path / "exit"
    source = cell.replace(line, line[: len(line) - len(line.lstrip())] + "_train(batch)")
    source = source.replace('"/tmp/roadvision_exit"', repr(str(exit_file)))

    def run(codes: list[int], min_batch: int = 4) -> list[int]:
        seen: list[int] = []

        def _train(batch: int) -> None:
            seen.append(batch)
            exit_file.write_text(f"{codes[len(seen) - 1]}\n")

        scope = {"Path": Path, "json": json, "BATCH": 16, "MIN_BATCH": min_batch, "_train": _train,
                 "SESSION_HOURS": 3.5, "MAX_TRAIN_HOURS": None, "CACHE": None,
                 "state_file": tmp_path / "none.json"}  # fmt: skip
        exec(compile(source, "train_cell", "exec"), scope)
        assert "--session-hours 3.5" in scope["EXTRA"] and "--max-hours" not in scope["EXTRA"]
        return seen

    assert run([4, 0]) == [16, 8]  # out of memory once: resumes with half the batch
    assert run([4, 4, 4]) == [16, 8, 4]  # never below MIN_BATCH
    assert "out of memory even at MIN_BATCH" in capsys.readouterr().out
    assert run([3]) == [16]  # paused: no retry


def test_e2_is_recommended_only_while_e1_still_improves(notebook: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    cell = section(notebook, 16)
    summary = {
        "mlflow_run_id": "abc", "dataset": {"dvc_md5": "d"}, "overall": {"mAP50": 0.5},
        "per_class": {"pothole": {"AP50": 0.4, "AP50-95": 0.2}},
        "training": {"best_epoch": 30, "epochs_trained": 30, "stopping_reason": "max_epochs"},
    }  # fmt: skip

    def verdict(curve: list[float], reason: str = "max_epochs") -> str:
        lines = ["  epoch,   metrics/mAP50-95(B)"] + [f"{i + 1}, {v}" for i, v in enumerate(curve)]
        (tmp_path / "results.csv").write_text("\n".join(lines) + "\n")
        scope = {"Path": Path, "json": json, "summary": {**summary, "training": {**summary["training"], "stopping_reason": reason}},
                 "state": {"git_commit": "f" * 40}, "RUN_DIR": tmp_path,
                 "EXPERIMENT": "colab_E1_yolo11n_dev50_640", "state_file": tmp_path / "s.json"}  # fmt: skip
        capsys.readouterr()
        exec(compile(cell, "result_cell", "exec"), scope)
        return capsys.readouterr().out

    rising = [0.01 * i for i in range(1, 31)]  # +0.01 per epoch up to epoch 30
    flat = [min(0.01 * i, 0.20) for i in range(1, 31)]  # no gain after epoch 20
    assert "E2 RECOMMENDED" in verdict(rising)
    assert "E2 not needed" in verdict(flat)
    assert "E2 not needed" in verdict(rising, reason="early_stopping")


def test_the_model_push_is_verified_in_the_remote_itself(notebook: dict, tmp_path: Path) -> None:
    import yaml

    remote, code, out = tmp_path / "remote", tmp_path / "code", tmp_path / "out"
    files = [{"md5": "a" * 32, "relpath": "best.pt"}, {"md5": "b" * 32, "relpath": "model.json"}]
    listing = "c" * 32 + ".dir"
    calls: list = []

    def store(md5: str, content: str = "x") -> None:
        path = remote / "files" / "md5" / md5[:2] / md5[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def sh(*command: object, **kwargs: object) -> None:
        calls.append(command)
        if command[:2] == ("dvc", "add"):
            pointer = code / f"{command[2]}.dvc"
            pointer.parent.mkdir(parents=True, exist_ok=True)
            pointer.write_text(yaml.safe_dump({"outs": [{"md5": listing, "path": "x"}]}))

    def run() -> None:
        scope = {"yaml": yaml, "json": json, "shutil": shutil, "Path": Path, "sh": sh, "PY": "python",
                 "REMOTE_DIR": remote, "CODE_DIR": code, "OUT_DIR": out, "RUN_DIR": tmp_path,
                 "EXPERIMENT": "colab_E1", "CONFIG": "c.yaml", "PUBLISH": True, "CAN_PUSH": True,
                 "state": {"status": "finished"}}  # fmt: skip
        exec(compile(section(notebook, 14), "dvc_cell", "exec"), scope)

    store(listing, json.dumps(files))
    store(files[0]["md5"])  # model.json never arrived
    with pytest.raises(RuntimeError, match=r"push NOT verified.*model\.json"):
        run()
    assert not (out / "dvc-pointers" / "colab_E1.dvc").exists(), "no pointer for an unverified push"
    store(files[1]["md5"])
    run()
    assert (out / "dvc-pointers" / "colab_E1.dvc").is_file()
    pushes = len([c for c in calls if c[:2] == ("dvc", "push")])
    run()  # already versioned and pushed: nothing is redone
    assert len([c for c in calls if c[:2] == ("dvc", "push")]) == pushes


def test_e2_gets_e1s_model_from_dvc_or_from_the_run_folder(notebook: dict, tmp_path: Path) -> None:
    import yaml

    cell = section(notebook, 9)
    config = "configs/train/colab_E2_yolo11n_dev50_640_continue.yaml"
    calls: list = []

    def run(code: Path) -> None:
        scope = {"yaml": yaml, "Path": Path, "PY": "python", "CODE_DIR": code, "CONFIG": config,
                 "CFG": yaml.safe_load((ROOT / config).read_text()), "sh": lambda *c, **k: calls.append(c)}  # fmt: skip
        exec(compile(cell, "experiment_cell", "exec"), scope)

    code = tmp_path / "code"
    (code / "configs" / "train").mkdir(parents=True)
    shutil.copyfile(ROOT / "configs/train/colab_E1_yolo11n_dev50_640.yaml", code / "configs/train/colab_E1_yolo11n_dev50_640.yaml")  # fmt: skip
    run(code)  # no pointer committed yet: rebuilt from E1's finished run on Drive
    assert calls[0][:4] == ("python", "-m", "roadvision.training.cli", "checkpoint")
    pointer = code / "models" / "checkpoints" / "colab_E1_yolo11n_dev50_640.dvc"
    pointer.parent.mkdir(parents=True)
    pointer.write_text("outs: []\n")
    calls.clear()
    run(code)  # committed on the PC: restored from the DVC remote
    assert calls[0] == ("dvc", "pull", pointer)
    assert calls[-1][3] == "show"


def test_evaluation_retries_with_half_the_batch_and_stops_on_other_errors(notebook: dict, tmp_path: Path) -> None:  # fmt: skip
    state = tmp_path / "state.json"
    state.write_text('{"status": "finished"}')

    def run(codes: list[int]) -> list[object]:
        batches: list[object] = []

        def call(*command: object, **kwargs: object) -> int:
            batches.append(command[-1])
            return codes[len(batches) - 1]

        scope = {"json": json, "Path": Path, "call": call, "PY": "python", "CONFIG": "c.yaml",
                 "RUN_DIR": tmp_path, "EXPERIMENT": "x", "state_file": state, "batch": 16}  # fmt: skip
        exec(compile(section(notebook, 13), "eval_cell", "exec"), scope)
        return batches

    assert run([4, 4, 0]) == [16, 8, 4]
    with pytest.raises(RuntimeError, match="evaluation failed"):
        run([2])


def test_a_config_missing_from_github_says_to_push(notebook: dict) -> None:
    cell = section(notebook, 4)
    check = cell.index("if not (CODE_DIR / CONFIG).is_file():")
    assert cell.index('"git", "checkout"') < check < cell.index("CFG = yaml.safe_load")
    assert "git push" in cell[check:]


def test_the_comparison_reads_each_runs_whole_image_metrics(notebook: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    runs = tmp_path / "runs"
    for name, value in (("colab_E1_yolo11n_dev50_640", 0.1996), ("colab_E3_yolo11n_dev50_tiles1024", 0.21)):  # fmt: skip
        (runs / name / "coco_val").mkdir(parents=True)
        metrics = {
            "mAP50": 0.45,
            "mAP50-95": value,
            "countries": {"Norway": {"mAP50-95": value / 2}},
        }
        (runs / name / "coco_val" / "metrics.json").write_text(json.dumps(metrics))
    scope = {"json": json, "OUT_DIR": tmp_path, "EXPERIMENT": "colab_E3_yolo11n_dev50_tiles1024"}
    exec(compile(section(notebook, 17), "compare_cell", "exec"), scope)
    out = capsys.readouterr().out
    assert "colab_E2_yolo11n_dev50_640_continue: no whole-image evaluation" in out
    assert "0.1996" in out and "0.2100" in out and "Norway" in out and "0.1050" in out
