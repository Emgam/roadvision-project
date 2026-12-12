"""The local MLflow store: moving it between machines, mirroring it, and the tracker itself."""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from roadvision.training.tracking import (
    DB_NAME,
    LOCK_NAME,
    MARKER_NAME,
    SYNC_NAME,
    LocalStore,
    MirrorBusyError,
    MirrorLease,
    StoreMirror,
    copy_new_files,
    copy_sqlite,
    localize_store,
    rewrite_artifact_uris,
)
from roadvision.utils.settings import Settings

COLAB = "file:///content/mlflow"


def make_store(path: Path, root_uri: str = COLAB, *, logged_models: bool = True) -> Path:
    """A database with the tables and columns MLflow keeps artifact locations in."""
    path.mkdir(parents=True, exist_ok=True)
    db = path / "mlflow.db"
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("CREATE TABLE experiments (experiment_id INTEGER, artifact_location TEXT)")  # fmt: skip
        connection.execute("CREATE TABLE runs (run_uuid TEXT, artifact_uri TEXT)")
        connection.executemany(
            "INSERT INTO experiments VALUES (?, ?)",
            [(1, f"{root_uri}/artifacts"), (2, "s3://bucket/elsewhere")],
        )
        connection.executemany(
            "INSERT INTO runs VALUES (?, ?)",
            [
                ("a", f"{root_uri}/artifacts/1/a/artifacts"),
                ("b", f"{root_uri}-old/artifacts/1/b/artifacts"),
                ("c", root_uri),
            ],
        )
        if logged_models:
            connection.execute("CREATE TABLE logged_models (model_id TEXT, artifact_location TEXT)")  # fmt: skip
            connection.execute("INSERT INTO logged_models VALUES ('m', ?)", (f"{root_uri}/artifacts/m",))  # fmt: skip
    (path / MARKER_NAME).write_text(json.dumps({"root_uri": root_uri}), encoding="utf-8")
    return db


def rows(db: Path, table: str, column: str) -> list[str]:
    with closing(sqlite3.connect(db)) as connection:
        return [r[0] for r in connection.execute(f"SELECT {column} FROM {table} ORDER BY rowid")]


def test_local_store_uris(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "mlflow")
    assert (
        store.tracking_uri
        == f"sqlite:///{(tmp_path / 'mlflow' / 'mlflow.db').resolve().as_posix()}"
    )
    assert store.artifacts_uri == (tmp_path / "mlflow" / "artifacts").resolve().as_uri()
    assert store.recorded_root() is None
    store.ensure()
    assert store.artifacts_path.is_dir()
    assert store.recorded_root() == store.root_uri


def test_rewrite_changes_only_whole_path_prefixes(tmp_path: Path) -> None:
    db = make_store(tmp_path / "s")
    changed = rewrite_artifact_uris(db, COLAB, "file:///C:/Users/owner/mlflow/")

    assert changed == 4
    assert rows(db, "experiments", "artifact_location") == [
        "file:///C:/Users/owner/mlflow/artifacts",
        "s3://bucket/elsewhere",
    ]
    assert rows(db, "runs", "artifact_uri") == [
        "file:///C:/Users/owner/mlflow/artifacts/1/a/artifacts",
        "file:///content/mlflow-old/artifacts/1/b/artifacts",  # another folder: untouched
        "file:///C:/Users/owner/mlflow",
    ]
    assert rows(db, "logged_models", "artifact_location") == ["file:///C:/Users/owner/mlflow/artifacts/m"]  # fmt: skip
    assert rewrite_artifact_uris(db, COLAB, COLAB) == 0


def test_rewrite_tolerates_older_schemas(tmp_path: Path) -> None:
    db = make_store(tmp_path / "s", logged_models=False)
    assert rewrite_artifact_uris(db, COLAB, "file:///x") == 3


def test_localize_store_copied_from_another_machine(tmp_path: Path) -> None:
    db = make_store(tmp_path / "copied")
    store = LocalStore(tmp_path / "copied")

    assert localize_store(store.path) == 4
    assert rows(db, "runs", "artifact_uri")[0] == f"{store.root_uri}/artifacts/1/a/artifacts"
    assert store.recorded_root() == store.root_uri
    assert localize_store(store.path) == 0  # idempotent


def test_localize_needs_a_store(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"mlflow\.db"):
        localize_store(tmp_path)


def test_copy_sqlite_replaces_the_target_atomically(tmp_path: Path) -> None:
    source = make_store(tmp_path / "a")
    target = tmp_path / "drive" / "mlflow.db"
    target.parent.mkdir()
    target.write_bytes(b"stale")

    copy_sqlite(source, target)

    assert rows(target, "runs", "run_uuid") == ["a", "b", "c"]
    assert [p.name for p in target.parent.iterdir()] == ["mlflow.db"]  # no partial file left


def test_copy_new_files_skips_unchanged(tmp_path: Path) -> None:
    source, target = tmp_path / "src", tmp_path / "dst"
    (source / "1" / "run").mkdir(parents=True)
    (source / "1" / "run" / "best.pt").write_bytes(b"weights")
    (source / "1" / "run" / "plot.png").write_bytes(b"png")
    assert copy_new_files(source, target) == 2
    assert copy_new_files(source, target) == 0
    (source / "1" / "run" / "plot.png").write_bytes(b"bigger png")
    assert copy_new_files(source, target) == 1
    assert (target / "1" / "run" / "plot.png").read_bytes() == b"bigger png"
    assert copy_new_files(tmp_path / "missing", target) == 0


def test_mirror_push_then_pull_in_a_new_session(tmp_path: Path) -> None:
    local = LocalStore(tmp_path / "content" / "mlflow")
    make_store(local.path, local.root_uri)
    (local.artifacts_path / "1" / "a").mkdir(parents=True)
    (local.artifacts_path / "1" / "a" / "best.pt").write_bytes(b"w")
    mirror = StoreMirror(local, tmp_path / "drive" / "mlflow")

    assert mirror.pull() is False  # no mirror yet
    mirror.push()
    assert (tmp_path / "drive" / "mlflow" / "artifacts" / "1" / "a" / "best.pt").is_file()
    with closing(sqlite3.connect(local.db_path)) as connection, connection:
        connection.execute("INSERT INTO runs VALUES ('newer', 'x')")  # local is ahead
    assert mirror.pull() is False  # the local store is never overwritten by the mirror
    assert "newer" in rows(local.db_path, "runs", "run_uuid")
    assert json.loads((tmp_path / "drive/mlflow" / MARKER_NAME).read_text())["root_uri"] == local.root_uri  # fmt: skip

    shutil.rmtree(local.path)  # the Colab VM is gone; a new one starts
    fresh = StoreMirror(LocalStore(tmp_path / "content2" / "mlflow"), tmp_path / "drive" / "mlflow")
    assert fresh.pull() is True
    restored = fresh.local
    assert (restored.artifacts_path / "1" / "a" / "best.pt").read_bytes() == b"w"
    assert rows(restored.db_path, "runs", "artifact_uri")[0] == f"{restored.root_uri}/artifacts/1/a/artifacts"  # fmt: skip


def test_pull_without_mirror_and_push_without_store_do_nothing(tmp_path: Path) -> None:
    mirror = StoreMirror(LocalStore(tmp_path / "local"), tmp_path / "drive")
    assert mirror.pull() is False
    mirror.push()
    assert not (tmp_path / "drive").exists()


# --------------------------------------------------------------------------- real MLflow
def test_mlflow_tracker_logs_resumes_mirrors_and_moves(tmp_path: Path) -> None:
    """The real MlflowClient on a SQLite store (skipped where MLflow is not installed)."""
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    from roadvision.training.tracking import MlflowTracker

    settings = Settings(
        project_root=tmp_path,
        _env_file=None,
        mlflow_dir=tmp_path / "content" / "mlflow",
        mlflow_mirror=tmp_path / "drive" / "mlflow",
    )
    tracker = MlflowTracker.open(settings, run_name="exp", tags={"experiment_id": "A"})
    tracker.log_params({"train.lr0": "0.01", "long": "x" * 7000})
    tracker.log_metrics({"val/mAP50": 0.5, "not_a_number": float("nan")}, step=1)
    tracker.log_metrics({"val/mAP50": 0.6}, step=2)
    tracker.set_tags({"status": "running"})
    artifact = tmp_path / "metrics.json"
    artifact.write_text('{"mAP50": 0.6}', encoding="utf-8")
    tracker.log_artifact(artifact, "training")
    tracker.finish("KILLED")
    run_id = tracker.run_id

    resumed = MlflowTracker.open(settings, run_name="exp", tags={}, run_id=run_id)
    assert resumed.run_id == run_id
    local = MlflowClient(tracking_uri=LocalStore(settings.mlflow_path).tracking_uri)
    run = local.get_run(run_id)
    assert run.info.status == "RUNNING"
    assert run.info.run_name == "exp"
    assert run.data.tags["experiment_id"] == "A"
    assert run.data.params["train.lr0"] == "0.01"
    assert len(run.data.params["long"]) == 6000
    assert "not_a_number" not in run.data.metrics
    history = local.get_metric_history(run_id, "val/mAP50")
    assert sorted((m.step, m.value) for m in history) == [(1, 0.5), (2, 0.6)]
    resumed.finish("FINISHED")

    unknown = MlflowTracker.open(settings, run_name="exp", tags={}, run_id="0" * 32)
    assert unknown.run_id != run_id  # not in the store: a new run instead of a crash
    unknown.finish("FINISHED")

    # Open the Drive copy on "another machine": artifact paths must follow the store.
    moved = tmp_path / "pc" / "mlflow"
    shutil.copytree(tmp_path / "drive" / "mlflow", moved)
    shutil.rmtree(tmp_path / "content" / "mlflow" / "artifacts")
    shutil.rmtree(tmp_path / "drive" / "mlflow" / "artifacts")
    assert localize_store(moved) >= 2
    pc = MlflowClient(tracking_uri=LocalStore(moved).tracking_uri)
    pc_run = pc.get_run(run_id)
    assert pc_run.info.status == "FINISHED"
    assert pc_run.info.artifact_uri.startswith(LocalStore(moved).artifacts_uri)
    assert [f.path for f in pc.list_artifacts(run_id, "training")] == ["training/metrics.json"]


# --------------------------------------------------------------------------- one writer per mirror
class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def lease(folder: Path, owner: str, clock: Clock) -> MirrorLease:
    return MirrorLease(folder, ttl=300, heartbeat=0, clock=clock, owner=owner)


def test_a_second_session_is_refused_while_the_first_holds_the_mirror(tmp_path: Path) -> None:
    clock, drive = Clock(), tmp_path / "drive" / "mlflow"
    first, second = lease(drive, "colab-a", clock), lease(drive, "colab-b", clock)
    first.acquire()
    assert json.loads((drive / LOCK_NAME).read_text())["owner"] == "colab-a"
    clock.now += 299
    with pytest.raises(MirrorBusyError, match=r"in use by another session.*expires in 1 s"):
        second.acquire()
    assert first.ensure() is True  # the holder renews its lease ...
    clock.now += 200
    with pytest.raises(MirrorBusyError):
        second.acquire()  # ... so it stays refused
    first.release()
    assert not (drive / LOCK_NAME).exists()
    second.acquire()  # released: free at once
    assert first.ensure() is False  # and the first session may no longer write


def test_the_lease_of_a_dead_session_expires(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:  # fmt: skip
    clock, drive = Clock(), tmp_path / "drive"
    lease(drive, "dead-runtime", clock).acquire()  # never released: the VM disappeared
    clock.now += 301
    with caplog.at_level(logging.WARNING):
        lease(drive, "new-runtime", clock).acquire()
    assert "taking over the expired MLflow mirror lease" in caplog.text
    assert json.loads((drive / LOCK_NAME).read_text())["owner"] == "new-runtime"


def test_the_same_process_may_reopen_and_a_damaged_lock_counts_as_held(tmp_path: Path) -> None:
    clock, drive = Clock(), tmp_path / "drive"
    lease(drive, "me", clock).acquire()
    lease(drive, "me", clock).acquire()  # re-entrant for one owner
    (drive / LOCK_NAME).write_text("{half a fi")  # mid-sync
    with pytest.raises(MirrorBusyError):  # unknown owner, file just written: not taken
        MirrorLease(drive, ttl=1e9, heartbeat=0, owner="other").acquire()


def test_a_push_never_overwrites_a_mirror_that_another_session_advanced(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:  # fmt: skip
    drive = tmp_path / "drive" / "mlflow"
    a = LocalStore(tmp_path / "colab_a" / "mlflow")
    make_store(a.path, a.root_uri)
    mirror_a = StoreMirror(a, drive)
    assert mirror_a.push() is True
    assert json.loads((drive / SYNC_NAME).read_text())["generation"] == 1

    mirror_b = StoreMirror(LocalStore(tmp_path / "colab_b" / "mlflow"), drive)
    assert mirror_b.pull() is True  # B starts from A's runs
    with closing(sqlite3.connect(mirror_b.local.db_path)) as connection, connection:
        connection.execute("INSERT INTO runs VALUES ('b_run', 'x')")
    assert mirror_b.push() is True  # generation 2: the mirror now holds B's run

    with closing(sqlite3.connect(a.db_path)) as connection, connection:
        connection.execute("INSERT INTO runs VALUES ('a_run', 'x')")
    assert "push 2" in (mirror_a.conflict() or "")
    with caplog.at_level(logging.ERROR):
        assert mirror_a.push() is False  # A is behind: pushing would delete b_run
        assert mirror_a.push() is False
    assert caplog.text.count("MLflow mirror NOT updated") == 1  # said once, not every epoch
    assert "b_run" in rows(drive / DB_NAME, "runs", "run_uuid")
    assert "a_run" not in rows(drive / DB_NAME, "runs", "run_uuid")


def test_a_push_checks_the_lease_too(tmp_path: Path) -> None:
    clock, drive = Clock(), tmp_path / "drive"
    local = LocalStore(tmp_path / "local")
    make_store(local.path, local.root_uri)
    mine = lease(drive, "me", clock)
    mine.acquire()
    mirror = StoreMirror(local, drive, mine)
    assert mirror.push() is True
    clock.now += 400  # this session stalled; another one took the mirror over
    lease(drive, "other", clock).acquire()
    assert mirror.push() is False
    mirror.close()
    assert json.loads((drive / LOCK_NAME).read_text())["owner"] == "other"  # not released


def test_mirrors_written_before_generations_existed_still_work(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    old = LocalStore(tmp_path / "old")
    make_store(old.path, old.root_uri)
    StoreMirror(old, drive).push()
    (drive / SYNC_NAME).unlink()  # a mirror made by the previous version
    fresh = StoreMirror(LocalStore(tmp_path / "new"), drive)
    assert fresh.pull() is True and fresh.local_generation() == 0
    assert fresh.conflict() is None and fresh.push() is True


def test_the_heartbeat_thread_keeps_the_lease_fresh_and_stops_on_release(tmp_path: Path) -> None:
    held = MirrorLease(tmp_path, ttl=5, heartbeat=0.05, owner="beating")
    held.acquire()
    first = json.loads((tmp_path / LOCK_NAME).read_text())["heartbeat"]
    deadline = time.time() + 5
    while json.loads((tmp_path / LOCK_NAME).read_text())["heartbeat"] == first:
        assert time.time() < deadline, "no heartbeat"
        time.sleep(0.02)
    held.release()
    assert not (tmp_path / LOCK_NAME).exists() and held._thread is None


def test_each_session_backs_up_the_mirror_once_before_its_first_push(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    local = LocalStore(tmp_path / "local")
    make_store(local.path, local.root_uri)
    first = StoreMirror(local, drive)
    first.push()  # nothing to back up yet
    assert not (drive / "backups").exists()
    for session in range(7):
        mirror = StoreMirror(local, drive)
        assert mirror.push() and mirror.push()  # pushed every epoch, backed up once
        names = sorted(p.name for p in (drive / "backups").glob("*.db"))
        assert len(names) == min(session + 1, 5)
    newest = sorted((drive / "backups").glob("*.db"))[-1]
    assert rows(newest, "runs", "run_uuid") == rows(drive / DB_NAME, "runs", "run_uuid")
    assert not list((drive / "backups").glob("*.partial"))
