"""roadvision-model register: the served ONNX file becomes a Model Registry version.

Runs the real MLflow client on a SQLite store with a Drive-style mirror (skipped where
MLflow is not installed).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("onnxruntime")

from roadvision.models.export import ExportError, export_onnx
from roadvision.models.registry import register_onnx
from roadvision.training.tracking import LocalStore, MlflowTracker, localize_store
from roadvision.utils.settings import Settings

from .test_export_benchmark import make_checkpoint, tiny_exporter


@pytest.fixture
def project(tmp_path: Path) -> tuple[Settings, Path, Path, str]:
    settings = Settings(
        project_root=tmp_path,
        _env_file=None,
        mlflow_dir=tmp_path / "pc" / "mlflow",
        mlflow_mirror=tmp_path / "drive" / "mlflow",
    )
    training = MlflowTracker.open(settings, run_name="colab_E2", tags={})  # the training run
    training.log_metrics({"final/mAP50": 0.4768})
    training.finish("FINISHED")
    checkpoint = make_checkpoint(tmp_path / "models" / "checkpoints" / "colab_E2")
    info = json.loads((checkpoint / "model.json").read_text())
    info["mlflow_run_id"] = training.run_id
    (checkpoint / "model.json").write_text(json.dumps(info))
    result = export_onnx(checkpoint, tmp_path / "models" / "onnx" / "colab_E2", exporter=tiny_exporter())  # fmt: skip
    return settings, checkpoint, result.model, training.run_id


def test_the_served_file_becomes_the_champion_version(project: tuple[Settings, Path, Path, str]) -> None:  # fmt: skip
    from mlflow.tracking import MlflowClient

    settings, checkpoint, onnx_path, run_id = project
    first = register_onnx(settings, checkpoint, onnx_path)
    assert (first.name, first.version, first.alias, first.created) == ("roadvision-detector", "1", "champion", True)  # fmt: skip

    client = MlflowClient(tracking_uri=LocalStore(settings.mlflow_path).tracking_uri)
    version = client.get_model_version_by_alias("roadvision-detector", "champion")
    digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    assert str(version.version) == "1" and version.run_id == run_id
    assert version.tags["sha256"] == digest and version.tags["val.mAP50-95"] == "0.2144"
    assert version.source == f"models:/{first.model_id}"
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.data.tags["registry.model"] == "roadvision-detector"  # fmt: skip

    # The registered artifact holds the very bytes that are served, plus the card.
    logged = client.get_logged_model(first.model_id)
    # file:///C:/... on Windows, file:///tmp/... elsewhere
    folder = Path(url2pathname(urlparse(logged.artifact_location).path))
    assert hashlib.sha256((folder / "model.onnx").read_bytes()).hexdigest() == digest
    assert "MLmodel" in {p.name for p in folder.iterdir()}

    # Same file again: no new version, the alias just moves (here: to a second alias).
    again = register_onnx(settings, checkpoint, onnx_path, alias="production")
    assert (again.version, again.created) == ("1", False)
    assert len(client.search_model_versions("name='roadvision-detector'")) == 1
    assert (
        str(client.get_model_version_by_alias("roadvision-detector", "production").version) == "1"
    )


def test_the_registry_travels_with_the_mirror(project: tuple[Settings, Path, Path, str], tmp_path: Path) -> None:  # fmt: skip
    from mlflow.tracking import MlflowClient

    settings, checkpoint, onnx_path, _ = project
    first = register_onnx(settings, checkpoint, onnx_path)
    moved = tmp_path / "docker" / "mlflow"
    shutil.copytree(tmp_path / "drive" / "mlflow", moved)
    localize_store(moved)
    with closing(sqlite3.connect(moved / "mlflow.db")) as db:
        (location,) = db.execute("SELECT storage_location FROM model_versions").fetchone()
    assert location.startswith(LocalStore(moved).artifacts_uri)
    client = MlflowClient(tracking_uri=LocalStore(moved).tracking_uri)
    version = client.get_model_version_by_alias("roadvision-detector", "champion")
    assert str(version.version) == first.version


def test_mismatches_are_refused(project: tuple[Settings, Path, Path, str], tmp_path: Path) -> None:  # fmt: skip
    settings, checkpoint, onnx_path, _ = project
    card = onnx_path.with_name("model_card.json")
    data = json.loads(card.read_text())
    card.write_text(json.dumps({**data, "sha256": "0" * 64}))
    with pytest.raises(ExportError, match=r"does not match model_card\.json"):
        register_onnx(settings, checkpoint, onnx_path)
    card.write_text(json.dumps(data))

    info = json.loads((checkpoint / "model.json").read_text())
    (checkpoint / "model.json").write_text(json.dumps({**info, "mlflow_run_id": "0" * 32}))
    with pytest.raises(ExportError, match="is not in the store"):
        register_onnx(settings, checkpoint, onnx_path)
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=LocalStore(settings.mlflow_path).tracking_uri)
    experiment = client.get_experiment_by_name("roadvision")
    assert len(client.search_runs([experiment.experiment_id])) == 1, "no stray run is left"
    with pytest.raises(ExportError, match="no ONNX model"):
        register_onnx(settings, checkpoint, tmp_path / "missing.onnx")


def test_register_command_defaults() -> None:
    from roadvision.models import cli

    args = cli.build_parser().parse_args(["register", "--checkpoint", "models/checkpoints/x"])
    assert (args.name, args.alias, args.onnx) == ("roadvision-detector", "champion", None)
    assert args.handler is cli.register_command
