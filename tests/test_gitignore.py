"""Guard rails: datasets and model weights must never be committable to Git.

The repository's .gitignore is copied into a throw-away Git repository, so this test works
before `git init` and never touches your real repository.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

GIT = shutil.which("git")
pytestmark = pytest.mark.skipif(GIT is None, reason="git is not installed")

MUST_BE_IGNORED = [
    "data/raw/RDD2022/Japan/train/images/Japan_000001.jpg",
    "data/raw/RDD2022/Japan/train/annotations/xmls/Japan_000001.xml",
    "data/processed/rdd2022_yolo/labels/train/Japan_000001.txt",
    "data/interim/rdd2022/images.csv",
    "data/processed/rdd2022_yolo/images/train/Japan_000001.jpg",
    "data/processed/rdd2022_yolo/labels/train.cache",
    "data/processed/rdd2022_yolo/dataset.yaml",
    "data/archives/RDD2022_Norway.zip",
    "data/archives/RDD2022_Norway.zip.part",
    "models/pretrained/yolo11n.pt",
    "models/onnx/best.onnx",
    "yolo11n.pt",
    "src/roadvision/some_weights.pth",
    "runs/detect/train/weights/best.pt",
    "mlruns/0/meta.yaml",
    "mlflow.db",
    "RDD2022_Japan.zip",
    ".env",
    ".env.local",
    ".venv/bin/python",
    "data/export/rdd2022_yolo.zip",
    "data/export/rdd2022_yolo.zip.json",
    "data/export/rdd2022_yolo.files.md5",
    "exports/roadvision-export-20261118-120000.zip",
    "runs/dev50_A_yolo11n_640/weights/last.pt",
    "data/processed/rdd2022_tiles1024/images/train/Norway_000001__x00000_y00000.jpg",
    "data/export/rdd2022_tiles1024.zip",
    "dist/roadvision_gpu_training_ready.zip",
    "models/checkpoints/E1_yolo11n_640_rfs/best.pt",
    "models/checkpoints/E1_yolo11n_640_rfs/model.json",
    "models/onnx/colab_E2_yolo11n_dev50_640_continue/model.onnx",
    "models/onnx/colab_E2_yolo11n_dev50_640_continue/model_card.json",
    "frontend/node_modules/react/index.js",
    "frontend/dist/index.html",
    "models/checkpoints/.gitignore",
]

MUST_BE_TRACKED = [
    "data/README.md",
    "data/raw.dvc",
    "data/.gitignore",
    "models/README.md",
    "models/onnx.dvc",
    ".env.example",
    "configs/data.yaml",
    "src/roadvision/utils/config.py",
    "dvc.yaml",
    "dvc.lock",
    "reports/data/README.md",
    "reports/data/issues.csv",
    "reports/data/figures/class_distribution.png",
    "reports/dataset/README.md",
    "reports/dataset/split_summary.json",
    "reports/dataset/samples/Japan.jpg",
    ".dvcignore",
    "data/subsets/dev50/selection.csv",
    "data/subsets/dev50/summary.json",
    "data/subsets/dev50/report.md",
    "data/splits/p60_20_20/assignment.csv",
    "reports/tiling/README.md",
    "reports/tiling/box_sizes.json",
    "constraints/train.txt",
    "docs/CLASSMATE_GPU_TRAINING_GUIDE.md",
    "configs/train/E1_yolo11n_640_rfs.yaml",
    "models/checkpoints/E1_yolo11n_640_rfs.dvc",
    "models/onnx/colab_E2_yolo11n_dev50_640_continue.dvc",
    "notebooks/train_colab.ipynb",
]


@pytest.fixture(scope="module")
def scratch_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    repo = tmp_path_factory.mktemp("gitignore_repo")
    subprocess.run([GIT, "init", "-q"], cwd=repo, check=True)
    source = Path(__file__).resolve().parents[1] / ".gitignore"
    shutil.copyfile(source, repo / ".gitignore")
    return repo


def is_ignored(repo: Path, path: str) -> bool:
    # --no-index: judge by the ignore rules alone, the file does not need to exist.
    completed = subprocess.run(
        [GIT, "check-ignore", "-q", "--no-index", path], cwd=repo, check=False
    )
    return completed.returncode == 0


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_data_weights_and_secrets_are_ignored(scratch_repo: Path, path: str) -> None:
    assert is_ignored(scratch_repo, path), f"{path} could be committed"


@pytest.mark.parametrize("path", MUST_BE_TRACKED)
def test_pointer_files_and_sources_are_not_ignored(scratch_repo: Path, path: str) -> None:
    assert not is_ignored(scratch_repo, path), f"{path} would be silently ignored"
