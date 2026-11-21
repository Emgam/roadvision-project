"""Build the code handoff ZIP for a training machine: source only, verifiable, no secrets.

    python -m roadvision.utils.handoff [--out dist/roadvision_gpu_training_ready.zip]

* **Files:** what Git would commit (``git ls-files --cached --others --exclude-standard``,
  so ``.gitignore`` applies), minus everything a training machine must not receive:
  virtual environments, caches, data, DVC cache, weights, run folders, MLflow stores,
  exports, logs, local configuration (``.env``, ``.dvc/config.local``). DVC metadata
  (``dvc.yaml``, ``dvc.lock``, ``.dvc/config``, ``*.dvc`` pointers) is kept.
* **Checks before writing:** no file above ``--max-file-mb``; no credential-looking content
  (API keys, tokens, private keys); no personal absolute path (``C:\\Users\\<name>``,
  ``/home/<name>``, ``/Users/<name>``). Any finding stops the build.
* **Archive:** deterministic (sorted entries, fixed timestamps), under ``roadvision/``, with
  ``roadvision/ARCHIVE_MANIFEST.sha256`` listing the SHA-256 of every other file
  (``sha256sum -c`` format). Next to the zip, ``<name>_SHA256.txt`` holds the zip's SHA-256.
* **Verification after writing:** the zip opens, every CRC is valid, every manifest hash
  matches, the essential files are present, and nothing excluded slipped in.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import re
import subprocess
import sys
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from roadvision.utils.paths import find_project_root

PREFIX = "roadvision"
MANIFEST = "ARCHIVE_MANIFEST.sha256"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)
EXCLUDED_DIRS = (
    ".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".ipynb_checkpoints", ".idea", ".vscode", "build", "dist", "runs",
    "mlruns", "mlartifacts", "mlflow", "exports",
)  # fmt: skip
EXCLUDED_PREFIXES = (
    "data/raw/", "data/interim/", "data/processed/", "data/export/", "data/archives/",
    ".dvc/cache/", ".dvc/tmp/", "models/pretrained/", "models/checkpoints/", "models/onnx/",
)  # fmt: skip
EXCLUDED_FILES = (
    "*.pt", "*.pth", "*.ckpt", "*.onnx", "*.engine", "*.torchscript", "*.safetensors",
    "*.tflite", "*.zip", "*.tar", "*.tar.gz", "*.tgz", "*.7z", "*.cache", "*.npy", "*.log",
    "*.db", "*.sqlite", "*.sqlite3", "*.pyc", "*.pyo", ".env", ".env.*", "*.egg-info",
    ".DS_Store", "Thumbs.db", "config.local", "*.part",
)  # fmt: skip
ALLOWED_FILES = (".env.example",)
ESSENTIAL = (
    "README.md", "pyproject.toml", "constraints/train.txt", "dvc.yaml", "dvc.lock",
    ".dvc/config", ".dvcignore", ".gitignore", "configs/data.yaml",
    "configs/train/yolo11n_baseline.yaml", "configs/train/E1_yolo11n_640_rfs.yaml",
    "configs/train/E4_yolo11n_tiles1024_rfs.yaml", "src/roadvision/gpu.py",
    "src/roadvision/data/tiling.py", "src/roadvision/data/subset.py",
    "src/roadvision/data/verify.py", "src/roadvision/training/train.py",
    "src/roadvision/training/tracking.py", "src/roadvision/training/sampling.py",
    "src/roadvision/training/final_eval.py", "src/roadvision/training/report.py",
    "docs/CLASSMATE_GPU_TRAINING_GUIDE.md", "docs/DATASET_PREPARATION.md",
    "docs/EXPERIMENTS.md", "docs/HANDOFF.md", "tests/conftest.py",
)  # fmt: skip
SECRET_PATTERNS = {
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "API key (sk-)": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "Google API key": re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "Kaggle key": re.compile(r"\"key\"\s*:\s*\"[0-9a-f]{32}\""),
    "credential assignment": re.compile(
        r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9/+_-]{16,}['\"]"
    ),
}
PERSONAL_PATH = re.compile(r"(?i)(?:[a-z]:[\\/]+users[\\/]+|/home/|/users/)([a-z0-9._-]+)")
PLACEHOLDER_USERS = {"owner", "trainer", "you", "user", "username", "name", "runner", "public"}


class HandoffError(RuntimeError):
    """The archive cannot be built safely."""


@dataclass(frozen=True)
class Archive:
    path: Path
    sha256: str
    files: int
    size_bytes: int


def is_excluded(relative: str) -> bool:
    path = PurePosixPath(relative)
    if path.name in ALLOWED_FILES:
        return False
    if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in path.parts[:-1]):
        return True
    if any(relative.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return True
    return any(fnmatch.fnmatch(path.name, pattern) for pattern in EXCLUDED_FILES)


def candidate_files(root: Path) -> list[str]:
    """Files Git would commit (tracked and untracked, ``.gitignore`` applied)."""
    try:
        output = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root, capture_output=True, check=True,
        ).stdout.decode("utf-8")  # fmt: skip
        listed = [p for p in output.split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        listed = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    return sorted(p for p in listed if (root / p).is_file() and not is_excluded(p))


def scan(root: Path, files: Iterable[str], max_file_mb: float) -> list[str]:
    """Problems that must stop the build: large files, secrets, personal paths."""
    problems = []
    for relative in files:
        path = root / relative
        size = path.stat().st_size
        if size > max_file_mb * 1e6:
            problems.append(f"{relative}: {size / 1e6:.1f} MB (limit {max_file_mb} MB)")
            continue
        text = path.read_bytes().decode("utf-8", errors="ignore")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                problems.append(f"{relative}: looks like a {label}")
        for match in PERSONAL_PATH.finditer(text):
            if match.group(1).lower() not in PLACEHOLDER_USERS:
                problems.append(f"{relative}: personal path {match.group(0)!r}")
                break
    return problems


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(root: Path, out: Path, max_file_mb: float = 5.0) -> Archive:
    files = candidate_files(root)
    if not files:
        raise HandoffError(f"no files found under {root}")
    problems = scan(root, files, max_file_mb)
    if problems:
        raise HandoffError("not packaged:\n  " + "\n  ".join(problems))
    contents = {relative: (root / relative).read_bytes() for relative in files}
    manifest = "".join(f"{sha256_bytes(data)}  {name}\n" for name, data in contents.items())
    contents[MANIFEST] = manifest.encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(contents):
            info = zipfile.ZipInfo(f"{PREFIX}/{name}", FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, contents[name])
    data = buffer.getvalue()
    out.write_bytes(data)
    digest = sha256_bytes(data)
    out.with_name(f"{out.stem}_SHA256.txt").write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    return Archive(out, digest, len(contents), len(data))


def verify(archive: Path, essential: Sequence[str] = ESSENTIAL) -> list[str]:
    """Problems found by reopening the archive (empty list: it is good)."""
    problems = []
    sidecar = archive.with_name(f"{archive.stem}_SHA256.txt")
    if sidecar.is_file():
        expected = sidecar.read_text(encoding="utf-8").split()[0]
        if sha256_bytes(archive.read_bytes()) != expected:
            problems.append(f"{archive.name}: SHA-256 differs from {sidecar.name}")
    else:
        problems.append(f"{sidecar.name} missing")
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad:
            problems.append(f"corrupt entry {bad}")
        names = [n.removeprefix(f"{PREFIX}/") for n in zf.namelist()]
        if not all(n.startswith(f"{PREFIX}/") for n in zf.namelist()):
            problems.append("entries outside the roadvision/ folder")
        manifest = zf.read(f"{PREFIX}/{MANIFEST}").decode("utf-8").splitlines()
        listed = {}
        for line in manifest:
            digest, name = line.split("  ", 1)
            listed[name] = digest
        for name in names:
            if name == MANIFEST:
                continue
            if listed.get(name) != sha256_bytes(zf.read(f"{PREFIX}/{name}")):
                problems.append(f"{name}: not in the manifest or hash differs")
            if is_excluded(name):
                problems.append(f"{name}: should have been excluded")
        if set(listed) != set(names) - {MANIFEST}:
            problems.append("manifest and archive list different files")
        missing = [e for e in essential if e not in names]
        if missing:
            problems.append(f"essential files missing: {missing}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m roadvision.utils.handoff")
    parser.add_argument("--out", default="dist/roadvision_gpu_training_ready.zip")
    parser.add_argument("--max-file-mb", type=float, default=5.0)
    args = parser.parse_args(argv)
    root = find_project_root()
    out = Path(args.out) if Path(args.out).is_absolute() else root / args.out
    try:
        archive = build(root, out, args.max_file_mb)
    except HandoffError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    problems = verify(archive.path)
    if problems:
        print("error: archive verification failed:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    print(f"{archive.path} ({archive.size_bytes / 1e6:.2f} MB, {archive.files} files)")
    print(f"SHA-256 {archive.sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
