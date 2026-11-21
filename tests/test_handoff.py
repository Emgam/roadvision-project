"""The handoff ZIP: only source, no data/weights/secrets/personal paths, verifiable."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pytest

from roadvision.utils.handoff import (
    MANIFEST,
    HandoffError,
    build,
    candidate_files,
    is_excluded,
    scan,
    verify,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "path",
    [
        ".venv/lib/x.py", "src/roadvision/__pycache__/a.pyc", ".pytest_cache/v", ".git/HEAD",
        "data/raw/RDD2022/Norway/train/images/a.jpg", "data/processed/rdd2022_tiles1024/a.txt",
        "data/export/rdd2022_yolo.zip", ".dvc/cache/files/md5/ab/cd", "runs/E1/weights/best.pt",
        "mlflow/mlflow.db", "models/pretrained/yolo11n.pt", ".env", ".dvc/config.local",
        "exports/roadvision-export.zip", "train.log", "dist/x.zip",
    ],
)  # fmt: skip
def test_unwanted_files_are_excluded(path: str) -> None:
    assert is_excluded(path)


@pytest.mark.parametrize(
    "path",
    ["dvc.yaml", "dvc.lock", ".dvc/config", ".dvcignore", "data/raw.dvc", "data/README.md",
     "data/subsets/dev50/selection.csv", ".env.example", "docs/HANDOFF.md", "src/roadvision/gpu.py"],
)  # fmt: skip
def test_source_and_dvc_metadata_are_kept(path: str) -> None:
    assert not is_excluded(path)


def make_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for relative in ("README.md", "src/a.py", "data/README.md", "data/raw/x.jpg", "runs/E1/best.pt"):  # fmt: skip
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(f"content of {relative}\n")
    return root


def test_secrets_and_personal_paths_stop_the_build(tmp_path: Path) -> None:
    root = make_repo(tmp_path)
    (root / "src" / "leak.py").write_text(
        'KAGGLE = {"username": "x", "key": "' + "a1" * 16 + '"}\n'
    )
    personal = "C:" + "\\" + "Users" + "\\" + "alice" + "\\" + "mlflow"  # not literal here
    (root / "src" / "path.py").write_text(f'STORE = "{personal}"\n')
    (root / "src" / "fine.py").write_text('STORE = "C:/Users/owner/mlflow"  # placeholder\n')
    problems = scan(root, ["src/leak.py", "src/path.py", "src/fine.py"], max_file_mb=5)
    assert any("Kaggle key" in p for p in problems)
    assert any("personal path" in p and "path.py" in p for p in problems)
    assert not any("fine.py" in p for p in problems)
    with pytest.raises(HandoffError, match="not packaged"):
        build(root, tmp_path / "out.zip")


def test_large_files_stop_the_build(tmp_path: Path) -> None:
    root = make_repo(tmp_path)
    (root / "src" / "big.bin").write_bytes(b"0" * 2_000_000)
    assert scan(root, ["src/big.bin"], max_file_mb=1)


def test_archive_is_deterministic_verified_and_clean(tmp_path: Path) -> None:
    root = make_repo(tmp_path)
    first = build(root, tmp_path / "a" / "pkg.zip")
    second = build(root, tmp_path / "b" / "pkg.zip")
    assert first.sha256 == second.sha256
    assert verify(first.path, essential=("README.md", "src/a.py")) == []
    with zipfile.ZipFile(first.path) as zf:
        names = zf.namelist()
    assert "roadvision/src/a.py" in names and f"roadvision/{MANIFEST}" in names
    assert not any("data/raw" in n or n.endswith(".pt") for n in names)
    sidecar = (tmp_path / "a" / "pkg_SHA256.txt").read_text().split()
    assert sidecar == [first.sha256, "pkg.zip"]


def test_tampering_is_detected(tmp_path: Path) -> None:
    root = make_repo(tmp_path)
    archive = build(root, tmp_path / "pkg.zip").path
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("roadvision/src/extra.py", "x = 1\n")
    problems = verify(archive, essential=())
    assert any("SHA-256 differs" in p for p in problems)
    assert any("extra.py" in p for p in problems)


@pytest.mark.skipif(not (ROOT / ".git").is_dir(), reason="needs the Git checkout")
def test_the_repository_itself_passes_the_scan() -> None:
    files = candidate_files(ROOT)
    assert "src/roadvision/gpu.py" in files and "dvc.lock" in files
    assert not any(f.endswith(".pt") or f.startswith("data/raw/") for f in files)
    assert scan(ROOT, files, max_file_mb=5) == []
    subprocess.run(["git", "--version"], check=True, capture_output=True)
