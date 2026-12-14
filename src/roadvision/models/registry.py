"""Register an ONNX export in the MLflow Model Registry (``roadvision-model register``).

The exact ``model.onnx`` that ``roadvision-serve`` loads (same bytes, same SHA-256) becomes
a version of the registered model ``roadvision-detector``:

1. it is logged as an MLflow model (ONNX flavour, input/output signature, the model card
   as an extra file) attached to the training run it came from, read from ``model.json``;
2. that logged model is registered as a new version, tagged with its SHA-256, experiment,
   commit and recorded scores;
3. the alias (``champion`` by default) is moved to that version.

Registering the same file again creates no new version; it only moves the alias. The
store is opened like every other run command (local SQLite store, Drive mirror under its
lease), so the registry travels with the MLflow store.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roadvision.models.export import CARD_NAME, ExportError, read_checkpoint, sha256
from roadvision.training.tracking import MlflowTracker
from roadvision.utils.log import get_logger
from roadvision.utils.settings import Settings

logger = get_logger(__name__)

REGISTERED_NAME = "roadvision-detector"
DEFAULT_ALIAS = "champion"
DESCRIPTION = (
    "Road damage detector (longitudinal, transverse and alligator cracks, potholes) trained "
    "on RDD2022 with Ultralytics YOLO11, exported to ONNX and served by roadvision-serve."
)


@dataclass(frozen=True)
class Registration:
    name: str
    version: str
    alias: str
    model_id: str | None
    run_id: str
    sha256: str
    created: bool


@contextmanager
def _tracking_uri(uri: str | None) -> Iterator[None]:
    """MLflow's registry looks a logged model up through the *global* tracking URI, not
    the client's; point it at our store for the duration of the call only."""
    import mlflow

    previous = mlflow.get_tracking_uri()
    if uri:
        mlflow.set_tracking_uri(uri)
    try:
        yield
    finally:
        mlflow.set_tracking_uri(previous)


def _signature(onnx_path: Path) -> Any:
    import numpy as np
    import onnx
    from mlflow.models.signature import ModelSignature
    from mlflow.types.schema import Schema, TensorSpec

    graph = onnx.load(str(onnx_path), load_external_data=False).graph

    def spec(value: Any) -> TensorSpec:
        dims = tuple(d.dim_value if d.dim_value > 0 else -1 for d in value.type.tensor_type.shape.dim)  # fmt: skip
        return TensorSpec(np.dtype(np.float32), dims, value.name)

    return ModelSignature(
        inputs=Schema([spec(graph.input[0])]), outputs=Schema([spec(graph.output[0])])
    )


def _version_tags(card: dict[str, Any], digest: str) -> dict[str, str]:
    source = card.get("source") or {}
    experiment = card.get("experiment")
    tags = {
        "sha256": digest,
        "experiment": experiment.get("name") if isinstance(experiment, dict) else str(experiment),
        "imgsz": str(card.get("imgsz")),
        "classes": json.dumps(card.get("classes"), sort_keys=True),
        "weights_sha256": str(source.get("weights_sha256")),
        "git_commit": str(source.get("git_commit")),
        "best_epoch": str(source.get("best_epoch")),
        "format": "onnx",
    }
    for key, value in (card.get("validation") or {}).items():
        if isinstance(value, int | float):
            tags[f"val.{key}"] = f"{value:.4f}"
    return tags


def _existing_version(client: Any, name: str, digest: str) -> Any | None:
    for version in client.search_model_versions(f"name='{name}'"):
        if version.tags.get("sha256") == digest:
            return version
    return None


def register_onnx(
    settings: Settings,
    checkpoint: Path,
    onnx_path: Path,
    *,
    name: str = REGISTERED_NAME,
    alias: str = DEFAULT_ALIAS,
    tracker_factory: Any = MlflowTracker.open,
) -> Registration:
    info = read_checkpoint(checkpoint)
    run_id = info.get("mlflow_run_id")
    if not run_id:
        raise ExportError(f"{checkpoint}/model.json has no MLflow run id to attach the model to")
    if not onnx_path.is_file():
        raise ExportError(
            f"no ONNX model at {onnx_path}: run roadvision-model export --checkpoint {checkpoint}"
        )
    card_path = onnx_path.with_name(CARD_NAME)
    if not card_path.is_file():
        raise ExportError(f"no {CARD_NAME} beside {onnx_path}: export it with roadvision-model")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    digest = sha256(onnx_path)
    if card.get("sha256") != digest:
        raise ExportError(f"{onnx_path.name} does not match {CARD_NAME} (SHA-256): export again")
    if (card.get("source") or {}).get("weights_sha256") != info.get("weights_sha256"):
        raise ExportError(f"{onnx_path} was not exported from {checkpoint}/best.pt")
    experiment = (info.get("experiment") or {}).get("name") or checkpoint.name

    tracker = tracker_factory(settings, experiment, {}, run_id=run_id)
    client = tracker.client
    if tracker.run_id != run_id:
        # The training run is not in this store, so a new run was opened: take it back.
        client.delete_run(tracker.run_id)
        tracker.sync()
        if getattr(tracker, "mirror", None) is not None:
            tracker.mirror.close()
        raise ExportError(
            f"MLflow run {run_id} of {experiment} is not in the store; set "
            "ROADVISION_MLFLOW_DIR / ROADVISION_MLFLOW_MIRROR to the store it was trained in"
        )
    try:
        existing = _existing_version(client, name, digest)
        created = existing is None
        model_id = None
        if existing is not None:
            version = str(existing.version)
            model_id = getattr(existing, "model_id", None)
            logger.info(f"{onnx_path.name} is already {name} version {version}")
        else:
            model_id, version = _log_and_register(
                client, tracker, run_id, name, onnx_path, card_path, card, digest, experiment
            )
        client.set_registered_model_alias(name, alias, version)
        tracker.set_tags({"registry.model": name, f"registry.version.{version}": alias})
    finally:
        tracker.finish("FINISHED")
    return Registration(name, version, alias, model_id, run_id, digest, created)


def _log_and_register(
    client: Any,
    tracker: Any,
    run_id: str,
    name: str,
    onnx_path: Path,
    card_path: Path,
    card: dict[str, Any],
    digest: str,
    experiment: str,
) -> tuple[str, str]:
    import mlflow.onnx
    import onnx
    from mlflow.exceptions import MlflowException

    experiment_id = client.get_run(run_id).info.experiment_id
    tags = _version_tags(card, digest)
    logged = client.create_logged_model(experiment_id, name="onnx", source_run_id=run_id, tags=tags)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "model"
        mlflow.onnx.save_model(
            onnx.load(str(onnx_path)),
            str(folder),
            signature=_signature(onnx_path),
            pip_requirements=["onnxruntime>=1.19", "onnx>=1.16"],
            metadata={"sha256": digest, "experiment": experiment},
            save_as_external_data=False,
            extra_files=[str(card_path)],
        )
        # Keep the very bytes that are served (and versioned with DVC), not a re-serialization.
        shutil.copyfile(onnx_path, folder / "model.onnx")
        client.log_model_artifacts(logged.model_id, str(folder))
    client.finalize_logged_model(logged.model_id, "READY")

    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name, description=DESCRIPTION)
    source = card.get("source") or {}
    with _tracking_uri(tracker.tracking_uri):
        version = client.create_model_version(
            name,
            source=f"models:/{logged.model_id}",
            run_id=run_id,
            model_id=logged.model_id,
            tags=tags,
            description=(
                f"ONNX export of {experiment} (best epoch {source.get('best_epoch')}), "
                f"SHA-256 {digest[:12]}; the file served by roadvision-serve and versioned "
                "with DVC in models/onnx/."
            ),
        )
    logger.info(f"registered {name} version {version.version} from run {run_id}")
    return logged.model_id, str(version.version)
