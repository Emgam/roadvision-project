"""Where a run happened: code version, package versions, hardware."""

from __future__ import annotations

import importlib.metadata as metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from roadvision.utils.hardware import cpu_name, gpu_info, memory_gb

PACKAGES = (
    "roadvision",
    "torch",
    "torchvision",
    "ultralytics",
    "albumentations",
    "mlflow",
    "numpy",
)
COMMIT_ENV = "ROADVISION_GIT_COMMIT"  # set by the Colab notebook from the code archive


def _git(args: list[str], cwd: Path) -> str | None:
    executable = shutil.which("git")
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def code_version(project_root: Path) -> dict[str, str]:
    commit = os.environ.get(COMMIT_ENV) or _git(["rev-parse", "HEAD"], project_root) or "unknown"
    status = _git(["status", "--porcelain", "--untracked-files=no"], project_root)
    dirty = "unknown" if status is None else str(bool(status)).lower()
    return {"git_commit": commit, "git_dirty": dirty}


def environment_info() -> dict[str, Any]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    total_ram, _ = memory_gb()
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count() or 0,
        "ram_gb": round(total_ram, 1) if total_ram else None,
        "packages": versions,
        "executable": sys.executable,
        "device": "cpu",
    }
    gpu = gpu_info()
    if gpu.available:
        info["device"] = gpu.name
        info["cuda"] = gpu.cuda
        info["gpu_memory_gb"] = round(gpu.total_gb, 1) if gpu.total_gb else None
    elif gpu.name.startswith("unknown"):
        info["device"] = gpu.name
    return info


def environment_params(code: dict[str, str], env: dict[str, Any]) -> dict[str, str]:
    params = {f"code.{k}": v for k, v in code.items()}
    params["env.python"] = env["python"]
    params["env.device"] = str(env["device"])
    params["env.gpu_name"] = str(env["device"])
    params["env.cuda"] = str(env.get("cuda") or "none")
    params["env.gpu_memory_gb"] = str(env.get("gpu_memory_gb") or "none")
    params["env.cpu"] = str(env.get("cpu", "unknown"))
    params["env.ram_gb"] = str(env.get("ram_gb") or "unknown")
    params["env.platform"] = str(env.get("platform", "unknown"))
    for package in ("torch", "ultralytics", "albumentations", "mlflow"):
        params[f"env.{package}"] = env["packages"].get(package, "unknown")
    return params
