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

One mirror, one writer. Pushing copies the WHOLE database, so two sessions pushing to the
same mirror would each delete the other's runs. Two guards prevent it:

* a lease (``session.lock`` in the mirror, refreshed every minute): a second session that
  finds a fresh lease refuses to start, before it has logged anything;
* a generation number (``sync.json`` in the mirror, ``mirror_sync.json`` locally): a push
  is refused when the mirror changed since this store last pulled or pushed it.

Before its first push, each session also keeps the mirror's database as it found it in
``backups/`` (the newest five), so even a wrong push can be undone by hand.

On a synced folder (Google Drive) both are best effort over a delay of seconds to a minute:
they stop the real mistakes (a second Colab tab, a classmate starting while you train, a
stale runtime coming back), not two starts within the same few seconds.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import socket
import sqlite3
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from roadvision.utils.log import get_logger
from roadvision.utils.paths import write_text_lf
from roadvision.utils.settings import Settings

logger = get_logger(__name__)

DB_NAME = "mlflow.db"
ARTIFACTS_NAME = "artifacts"
MARKER_NAME = "store.json"
LOCK_NAME = "session.lock"  # in the mirror: which session may write it
SYNC_NAME = "sync.json"  # in the mirror: generation of the last push
LOCAL_SYNC_NAME = "mirror_sync.json"  # in the local store: generation it last synced with
BACKUPS_NAME = "backups"  # in the mirror: the database as each session found it
BACKUPS_KEPT = 5
LEASE_TTL_S = 300.0  # a lease not refreshed for 5 minutes belongs to a dead session
HEARTBEAT_S = 60.0
# One identity per process: a process may reopen the tracker without locking itself out.
PROCESS_OWNER = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"
_URI_COLUMNS = (
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
    ("model_versions", "storage_location"),  # Model Registry versions of logged models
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


class MirrorBusyError(RuntimeError):
    """Another session is using the mirror, or changed it since this store synced."""


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):  # half-synced or damaged: treat as present, unknown owner
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        return {"owner": "unreadable", "heartbeat": mtime}
    return data if isinstance(data, dict) else {"owner": "unreadable", "heartbeat": 0.0}


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Atomic replace, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(dict(data), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(partial, path)


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=UTC).isoformat(timespec="seconds")


class MirrorLease:
    """The right of ONE session to write a mirror folder, held in ``<mirror>/session.lock``.

    The holder refreshes it every `heartbeat` seconds (a daemon thread; 0 = no thread, for
    tests); a lease older than `ttl` belongs to a session that died and may be taken over.
    """

    def __init__(self, folder: Path, ttl: float = LEASE_TTL_S, heartbeat: float = HEARTBEAT_S, clock: Callable[[], float] = time.time, owner: str = PROCESS_OWNER) -> None:  # fmt: skip
        self.folder = folder
        self.ttl = ttl
        self.heartbeat = heartbeat
        self.clock = clock
        self.owner = owner
        self.started: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def path(self) -> Path:
        return self.folder / LOCK_NAME

    def read(self) -> dict[str, Any] | None:
        return _read_json(self.path)

    def holder(self) -> dict[str, Any] | None:
        """The lease of ANOTHER live session, or None if this one may write."""
        current = self.read()
        if current is None or current.get("owner") == self.owner:
            return None
        if self.clock() - float(current.get("heartbeat", 0.0)) >= self.ttl:
            return None  # stale: that session died without releasing
        return current

    def _write(self) -> None:
        now = self.clock()
        self.started = self.started or now
        _write_json(self.path, {
            "owner": self.owner,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started": self.started,
            "heartbeat": now,
            "started_utc": _iso(self.started),
            "heartbeat_utc": _iso(now),
        })  # fmt: skip

    def describe(self, lease: Mapping[str, Any]) -> str:
        age = max(0.0, self.clock() - float(lease.get("heartbeat", 0.0)))
        wait = max(0.0, self.ttl - age)
        return (
            f"the MLflow mirror {self.folder} is in use by another session (host "
            f"{lease.get('host', '?')}, pid {lease.get('pid', '?')}, started "
            f"{lease.get('started_utc', '?')}, last seen {age:.0f} s ago). Two sessions "
            "pushing the same mirror would delete each other's runs. Wait for that session to "
            f"finish; if it is gone (closed tab, ended runtime) its lease expires in {wait:.0f} s "
            f"by itself, or delete {self.path} once you are sure. To train in parallel, give "
            "each session its own ROADVISION_MLFLOW_MIRROR folder."
        )

    def acquire(self) -> None:
        current = self.holder()
        if current is not None:
            raise MirrorBusyError(self.describe(current))
        previous = self.read()
        if previous is not None and previous.get("owner") != self.owner:
            logger.warning(
                f"taking over the expired MLflow mirror lease of {previous.get('host', '?')} "
                f"(last seen {previous.get('heartbeat_utc', '?')})"
            )
        self._write()
        if (self.read() or {}).get("owner") != self.owner:  # someone wrote in between
            raise MirrorBusyError(self.describe(self.read() or {}))
        if self.heartbeat > 0 and self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._beat, name="mlflow-mirror-lease", daemon=True)  # fmt: skip
            self._thread.start()
        atexit.register(self.release)

    def ensure(self) -> bool:
        """Before writing: True if this session (still) holds the lease, renewing it."""
        if self.holder() is not None:
            return False
        self._write()
        return True

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat):
            try:
                if not self.ensure():
                    logger.error("lost the MLflow mirror lease to another session")
                    return
            except OSError as exc:  # Drive briefly unavailable: try again next beat
                logger.warning(f"could not refresh the MLflow mirror lease: {exc}")

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        self._thread = None
        try:
            if (self.read() or {}).get("owner") == self.owner:
                self.path.unlink()
        except OSError:
            pass  # expires by itself


class StoreMirror:
    """Keeps a copy of a local store in another folder (e.g. Google Drive)."""

    def __init__(self, local: LocalStore, mirror: Path, lease: MirrorLease | None = None) -> None:
        self.local = local
        self.mirror = LocalStore(mirror)
        self.lease = lease
        self.refused = False
        self.backed_up = False

    # generation: how many pushes the mirror has received (0 for a mirror older than this)
    def mirror_generation(self) -> int:
        return int((_read_json(self.mirror.path / SYNC_NAME) or {}).get("generation", 0))

    def local_generation(self) -> int:
        return int((_read_json(self.local.path / LOCAL_SYNC_NAME) or {}).get("generation", 0))

    def _set_local_generation(self, generation: int) -> None:
        _write_json(self.local.path / LOCAL_SYNC_NAME, {"generation": generation, "mirror": str(self.mirror.path)})  # fmt: skip

    def conflict(self) -> str | None:
        """Why pushing would destroy runs that only the mirror has, or None."""
        if not (self.local.db_path.is_file() and self.mirror.db_path.is_file()):
            return None
        mirror, local = self.mirror_generation(), self.local_generation()
        if mirror == local:
            return None
        pushed = _read_json(self.mirror.path / SYNC_NAME) or {}
        return (
            f"the MLflow mirror {self.mirror.path} was updated by another session (push "
            f"{mirror}, from {pushed.get('host', '?')} at {pushed.get('pushed_utc', '?')}) after "
            f"this machine's local store {self.local.path} last synced with it (push {local}). "
            "Pushing would delete that session's runs. Move the local store aside (rename the "
            "folder) and start again: the mirror is then restored, and nothing is lost."
        )

    def pull(self) -> bool:
        """Start of a session: restore the store from the mirror if there is none locally."""
        if self.local.db_path.is_file() or not self.mirror.db_path.is_file():
            return False
        self.local.path.mkdir(parents=True, exist_ok=True)
        generation = self.mirror_generation()  # read first: what we copy is at least this
        copy_sqlite(self.mirror.db_path, self.local.db_path)
        copy_new_files(self.mirror.artifacts_path, self.local.artifacts_path)
        marker = self.mirror.path / MARKER_NAME
        if marker.is_file():
            shutil.copyfile(marker, self.local.path / MARKER_NAME)
        localize_store(self.local.path)
        self._set_local_generation(generation)
        logger.info(f"restored the MLflow store from {self.mirror.path}")
        return True

    def push(self) -> bool:
        """Copy the store to the mirror; refused (False, logged once) if that would lose runs."""
        if not self.local.db_path.is_file():
            return False
        problem = self.conflict()
        if problem is None and self.lease is not None and not self.lease.ensure():
            problem = self.lease.describe(self.lease.read() or {})
        if problem is not None:
            if not self.refused:
                logger.error(f"MLflow mirror NOT updated: {problem}")
                self.refused = True
            return False
        generation = self.mirror_generation() + 1
        if not self.backed_up:
            self.backup()
        copy_sqlite(self.local.db_path, self.mirror.db_path)
        copy_new_files(self.local.artifacts_path, self.mirror.artifacts_path)
        marker = self.local.path / MARKER_NAME
        if marker.is_file():
            shutil.copyfile(marker, self.mirror.path / MARKER_NAME)
        now = time.time()
        _write_json(self.mirror.path / SYNC_NAME, {"generation": generation, "host": socket.gethostname(), "pushed": now, "pushed_utc": _iso(now)})  # fmt: skip
        self._set_local_generation(generation)
        return True

    def backup(self) -> Path | None:
        """Keep the mirror's database as this session found it (the newest few are kept).

        The mirror's database is only ever replaced whole (atomic rename), so a plain copy
        is a consistent snapshot; it never involves SQLite on the synced folder.
        """
        self.backed_up = True
        if not self.mirror.db_path.is_file():
            return None
        folder = self.mirror.path / BACKUPS_NAME
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = folder / f"mlflow-{stamp}-push{self.mirror_generation():06d}.db"
        partial = target.with_name(target.name + ".partial")
        shutil.copyfile(self.mirror.db_path, partial)
        os.replace(partial, target)
        for old in sorted(folder.glob("mlflow-*.db"))[:-BACKUPS_KEPT]:
            old.unlink(missing_ok=True)
        return target

    def close(self) -> None:
        if self.lease is not None:
            self.lease.release()


# --------------------------------------------------------------------------- MLflow tracker
def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class MlflowTracker:
    """A :class:`Tracker` backed by ``MlflowClient`` (no global MLflow state is touched)."""

    def __init__(
        self,
        client: object,
        run_id: str,
        mirror: StoreMirror | None,
        tracking_uri: str | None = None,
    ) -> None:
        self.client = client
        self.run_id = run_id
        self.mirror = mirror
        self.tracking_uri = tracking_uri  # needed by the Model Registry (see models.registry)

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
            tracking_uri = remote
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
                lease = MirrorLease(settings.mlflow_mirror_path)
                lease.acquire()  # before anything is read or written
                mirror = StoreMirror(store, settings.mlflow_mirror_path, lease)
                problem = mirror.conflict()
                if problem is not None:
                    lease.release()
                    raise MirrorBusyError(problem)
                mirror.pull()
            store.ensure()
            tracking_uri = store.tracking_uri
            client = MlflowClient(tracking_uri=tracking_uri)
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
                return cls(client, run_id, mirror, tracking_uri)
            except MlflowException:
                logger.warning(f"MLflow run {run_id} not found in the store; starting a new run")
        run = client.create_run(experiment_id, run_name=run_name, tags=dict(tags))
        logger.info(f"MLflow: run {run.info.run_id} in experiment '{name}'")
        return cls(client, run.info.run_id, mirror, tracking_uri)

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
        if self.mirror is not None:
            self.mirror.close()
