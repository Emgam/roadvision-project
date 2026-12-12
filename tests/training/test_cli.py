from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from roadvision.training import cli
from roadvision.training.callbacks import TrainingPaused
from roadvision.training.dataset import DatasetError
from roadvision.training.tracking import MirrorBusyError
from roadvision.training.train import TrainingError, TrainOptions, run_training
from roadvision.utils.config import ConfigError
from roadvision.utils.settings import get_settings

from .conftest import Harness
from .fakes import json_resumable
from .test_tracking import make_store

CONFIG = "configs/train/test.yaml"


@pytest.fixture
def root(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ROADVISION_PROJECT_ROOT", str(harness.project.root))
    monkeypatch.setenv("ROADVISION_LOG_LEVEL", "WARNING")
    monkeypatch.setattr(cli, "cuda_available", lambda: True)  # these tests are not about the GPU
    get_settings.cache_clear()
    return harness.project.root


def test_run_passes_machine_options(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(config: Path, settings: Any, options: TrainOptions) -> Any:
        seen.update(config=config, root=settings.project_root, options=options)
        return SimpleNamespace(metrics_file=Path("metrics.json"))

    monkeypatch.setattr(cli, "run_training", fake_run)
    argv = ["run", "--config", CONFIG, "--device", "0", "--workers", "2"]
    assert cli.main([*argv, "--session-hours", "11.5", "--restart"]) == 0
    assert seen == {
        "config": Path(CONFIG),
        "root": root,
        "options": TrainOptions(device="0", workers=2, session_hours=11.5, restart=True),
    }
    assert cli.main(["run", "--config", CONFIG]) == 0
    assert seen["options"] == TrainOptions()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (TrainingPaused(4, 11.5), 3),
        (TrainingError("finished"), 2),
        (DatasetError("missing"), 2),
        (ConfigError("bad"), 2),
        (FileNotFoundError("weights"), 2),
        (MirrorBusyError("in use by another session"), 2),
    ],
)
def test_exit_codes(root: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, code: int) -> None:  # fmt: skip

    def fail(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(cli, "run_training", fail)
    assert cli.main(["run", "--config", CONFIG]) == code


@pytest.mark.parametrize("hours", ["0", "-1", "nan"])
def test_session_hours_must_be_positive(root: Path, hours: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["run", "--config", CONFIG, "--session-hours", hours])
    assert exit_info.value.code == 2


def test_run_pause_resume_and_refuse(harness: Harness, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    fakes = partial(
        run_training,
        model_factory=harness.world.factory,
        tracker_factory=harness.store.open,
        resumable=json_resumable,
    )
    monkeypatch.setattr(cli, "run_training", fakes)
    paused = ["run", "--config", CONFIG, "--session-hours", "0.000001"]

    assert cli.main(paused) == 3
    assert cli.main(paused) == 3
    assert cli.main(["run", "--config", CONFIG]) == 0
    assert (harness.run_dir / "metrics.json").is_file()
    assert cli.main(["run", "--config", CONFIG]) == 2  # finished: needs --restart
    assert harness.state()["sessions"] == 3


def test_show_tells_what_the_next_run_will_do(harness: Harness, root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    import json

    def show() -> dict[str, Any]:
        capsys.readouterr()
        assert cli.main(["show", "--config", CONFIG]) == 0
        return json.loads(capsys.readouterr().out)

    first = show()
    assert first["next_run_will"] == "start a new training" and first["state"] is None
    assert first["experiment"] == "test_run" and "epochs" in first["ultralytics_args"]
    fakes = partial(run_training, model_factory=harness.world.factory, tracker_factory=harness.store.open, resumable=json_resumable)  # fmt: skip
    monkeypatch.setattr(cli, "run_training", fakes)
    assert cli.main(["run", "--config", CONFIG, "--session-hours", "0.000001"]) == 3
    paused = show()
    assert paused["next_run_will"] == "resume from last.pt"
    assert paused["state"]["stopping_reason"] == "paused" and paused["state"]["sessions"] == 1
    assert cli.main(["run", "--config", CONFIG]) == 0
    assert show()["next_run_will"].startswith("nothing: finished")


def test_localize_and_ui_use_the_configured_store(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    store = root / "mlflow"
    make_store(store)
    assert cli.main(["localize"]) == 0
    assert store.resolve().as_uri() in (store / "store.json").read_text(encoding="utf-8")

    commands: list[list[str]] = []
    monkeypatch.setattr(cli.subprocess, "call", lambda command: commands.append(command) or 0)
    assert cli.main(["ui", "--port", "5001"]) == 0
    (command,) = commands
    assert command[1:4] == ["-m", "mlflow", "ui"]
    assert command[command.index("--backend-store-uri") + 1].startswith("sqlite:///")
    assert command[command.index("--backend-store-uri") + 1].endswith("/mlflow/mlflow.db")
    assert command[-2:] == ["--port", "5001"]


def test_store_option_and_missing_store(root: Path, tmp_path: Path) -> None:
    make_store(tmp_path / "downloaded")
    assert cli.main(["localize", "--store", str(tmp_path / "downloaded")]) == 0
    assert cli.main(["localize", "--store", str(tmp_path / "nothing")]) == 2
