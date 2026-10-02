"""Experiment tracking with MLflow.

Local store layout (``ROADVISION_MLFLOW_DIR``)::

    mlflow/
    ├── mlflow.db        # SQLite backend: experiments, runs, params, metrics, tags
    ├── artifacts/       # files logged by runs (weights, plots, metrics.json)
    └── store.json       # the absolute URI the artifact paths were written with

MLflow stores artifact locations as absolute ``file://`` URIs. A store copied to another
machine (Colab -> Google Drive -> your PC) therefore needs those URIs rewritten, which
:func:`localize_store` does using ``store.json``.

On Colab, the store lives on the fast local disk and is mirrored to Google Drive after
every epoch (``ROADVISION_MLFLOW_MIRROR``), so nothing is lost when a session ends.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Protocol

from roadvision.utils.log import get_logger
from roadvision.utils.paths import write_text_lf
from roadvision.utils.settings import Settings

logger = get_logger(__name__)

DB_NAME = "mlflow.db"
ARTIFACTS_NAME = "artifacts"
MARKER_NAME = "store.json"
_URI_COLUMNS = (
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
)
MAX_PARAMS_PER_BATCH = 100
MAX_METRICS_PER_BATCH = 1000
MAX_PARAM_LENGTH = 6000


class Tracker(Protocol):
    """What the training code needs from an experiment tracker."""

    run_id: str

    def log_params(self, params: Mapping[str, str]) -> None: ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None: ...

    def set_tags(self, tags: Mapping[str, str]) -> None: ...

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None: ...

    def sync(self) -> None: ...

    def finish(self, status: str) -> None: ...


# --------------------------------------------------------------------------- local store
class LocalStore:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()

    @property
    def db_path(self) -> Path:
        return self.path / DB_NAME

    @property
    def artifacts_path(self) -> Path:
        return self.path / ARTIFACTS_NAME

    @property
    def tracking_uri(self) -> str:
        return f"sqlite:///{self.db_path.as_posix()}"

    @property
    def artifacts_uri(self) -> str:
        return self.artifacts_path.as_uri()

    @property
    def root_uri(self) -> str:
        return self.path.as_uri()

    def ensure(self) -> None:
        self.artifacts_path.mkdir(parents=True, exist_ok=True)
        if not (self.path / MARKER_NAME).is_file():
            self._write_marker()

    def _write_marker(self) -> None:
        write_text_lf(self.path / MARKER_NAME, json.dumps({"root_uri": self.root_uri}) + "\n")

    def recorded_root(self) -> str | None:
        marker = self.path / MARKER_NAME
        if not marker.is_file():
            return None
        return json.loads(marker.read_text(encoding="utf-8")).get("root_uri")


def rewrite_artifact_uris(db: Path, old_root: str, new_root: str) -> int:
    """Replace the `old_root` prefix of every stored artifact URI. Returns rows changed.

    Only whole path components match: ``file:///a/mlflow`` does not touch
    ``file:///a/mlflow-old/...``.
    """
    old_root, new_root = old_root.rstrip("/"), new_root.rstrip("/")
    if old_root == new_root:
        return 0
    changed = 0
    with closing(sqlite3.connect(db)) as connection, connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for table, column in _URI_COLUMNS:
            if table not in tables:
                continue
            columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
            if column not in columns:
                continue
            cursor = connection.execute(
                f"UPDATE {table} SET {column} = ? || substr({column}, ?) "
                f"WHERE {column} = ? OR substr({column}, 1, ?) = ?",
                (new_root, len(old_root) + 1, old_root, len(old_root) + 1, old_root + "/"),
            )
            changed += cursor.rowcount
    return changed


def localize_store(path: Path) -> int:
    """Make a store copied from another machine point at its artifacts here."""
    store = LocalStore(path)
    if not store.db_path.is_file():
        raise FileNotFoundError(f"no MLflow store at {store.path} ({DB_NAME} missing)")
    old_root = store.recorded_root()
    changed = 0
    if old_root and old_root != store.root_uri:
        changed = rewrite_artifact_uris(store.db_path, old_root, store.root_uri)
        logger.info(f"rewrote {changed} artifact locations: {old_root} -> {store.root_uri}")
    store._write_marker()
    return changed


# --------------------------------------------------------------------------- mirror
def copy_sqlite(source: Path, target: Path) -> None:
    """Consistent copy of a live SQLite database (backup API), replacing `target` atomically.

    The snapshot is taken on local disk first, so no SQLite journal is ever written on a
    network filesystem such as Google Drive.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / DB_NAME
        with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(snapshot)) as dst:
            src.backup(dst)
        partial = target.with_name(target.name + ".partial")
        shutil.copyfile(snapshot, partial)
        os.replace(partial, target)


def copy_new_files(source: Path, target: Path) -> int:
    """Copy files missing in `target` or with a different size (artifacts are write-once)."""
    copied = 0
    if not source.is_dir():
        return 0
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        destination = target / path.relative_to(source)
        if destination.is_file() and destination.stat().st_size == path.stat().st_size:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        copied += 1
    return copied


class StoreMirror:
    """Keeps a copy of a local store in another folder (e.g. Google Drive)."""

    def __init__(self, local: LocalStore, mirror: Path) -> None:
        self.local = local
        self.mirror = LocalStore(mirror)

    def pull(self) -> bool:
        """Start of a session: restore the store from the mirror if there is none locally."""
        if self.local.db_path.is_file() or not self.mirror.db_path.is_file():
            return False
        self.local.path.mkdir(parents=True, exist_ok=True)
        copy_sqlite(self.mirror.db_path, self.local.db_path)
        copy_new_files(self.mirror.artifacts_path, self.local.artifacts_path)
        marker = self.mirror.path / MARKER_NAME
        if marker.is_file():
            shutil.copyfile(marker, self.local.path / MARKER_NAME)
        localize_store(self.local.path)
        logger.info(f"restored the MLflow store from {self.mirror.path}")
        return True

    def push(self) -> None:
        if not self.local.db_path.is_file():
            return
        copy_sqlite(self.local.db_path, self.mirror.db_path)
        copy_new_files(self.local.artifacts_path, self.mirror.artifacts_path)
        marker = self.local.path / MARKER_NAME
        if marker.is_file():
            shutil.copyfile(marker, self.mirror.path / MARKER_NAME)


# --------------------------------------------------------------------------- MLflow tracker
def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class MlflowTracker:
    """A :class:`Tracker` backed by ``MlflowClient`` (no global MLflow state is touched)."""

    def __init__(self, client: object, run_id: str, mirror: StoreMirror | None) -> None:
        self.client = client
        self.run_id = run_id
        self.mirror = mirror

    @classmethod
    def open(
        cls,
        settings: Settings,
        run_name: str,
        tags: Mapping[str, str],
        run_id: str | None = None,
    ) -> MlflowTracker:
        """Resume run `run_id` if the store still has it, otherwise start a new run."""
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient

        mirror = None
        remote = settings.remote_tracking_uri
        if remote:
            client = MlflowClient(tracking_uri=remote)
            artifact_location = None
        else:
            if settings.mlflow_tracking_uri:
                logger.warning(
                    f"MLFLOW_TRACKING_URI={settings.mlflow_tracking_uri} is not a server URL and "
                    f"is ignored; runs are stored in {settings.mlflow_path}"
                )
            store = LocalStore(settings.mlflow_path)
            if settings.mlflow_mirror_path is not None:
                mirror = StoreMirror(store, settings.mlflow_mirror_path)
                mirror.pull()
            store.ensure()
            client = MlflowClient(tracking_uri=store.tracking_uri)
            artifact_location = store.artifacts_uri

        name = settings.mlflow_experiment_name
        experiment = client.get_experiment_by_name(name)
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else client.create_experiment(name, artifact_location=artifact_location)
        )
        if run_id is not None:
            try:
                client.get_run(run_id)
                client.update_run(run_id, status="RUNNING")
                logger.info(f"MLflow: resuming run {run_id}")
                return cls(client, run_id, mirror)
            except MlflowException:
                logger.warning(f"MLflow run {run_id} not found in the store; starting a new run")
        run = client.create_run(experiment_id, run_name=run_name, tags=dict(tags))
        logger.info(f"MLflow: run {run.info.run_id} in experiment '{name}'")
        return cls(client, run.info.run_id, mirror)

    def log_params(self, params: Mapping[str, str]) -> None:
        from mlflow.entities import Param

        items = [Param(k, str(v)[:MAX_PARAM_LENGTH]) for k, v in sorted(params.items())]
        for chunk in _chunks(items, MAX_PARAMS_PER_BATCH):
            self.client.log_batch(self.run_id, params=chunk)  # type: ignore[attr-defined]

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        items = [
            Metric(k, float(v), now, step or 0)
            for k, v in sorted(metrics.items())
            if v is not None and math.isfinite(float(v))
        ]
        for chunk in _chunks(items, MAX_METRICS_PER_BATCH):
            self.client.log_batch(self.run_id, metrics=chunk)  # type: ignore[attr-defined]

    def set_tags(self, tags: Mapping[str, str]) -> None:
        from mlflow.entities import RunTag

        items = [RunTag(k, str(v)) for k, v in sorted(tags.items())]
        for chunk in _chunks(items, MAX_PARAMS_PER_BATCH):
            self.client.log_batch(self.run_id, tags=chunk)  # type: ignore[attr-defined]

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        self.client.log_artifact(self.run_id, str(path), artifact_path)  # type: ignore[attr-defined]

    def sync(self) -> None:
        if self.mirror is not None:
            self.mirror.push()

    def finish(self, status: str) -> None:
        self.client.set_terminated(self.run_id, status=status)  # type: ignore[attr-defined]
        self.sync()
