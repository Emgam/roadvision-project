"""What this machine has: CPU, memory and GPU, for the environment check and MLflow.

Everything here degrades gracefully: a value that cannot be read is reported as unknown
instead of failing, because these facts describe a run, they do not decide it.
"""

from __future__ import annotations

import importlib
import os
import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ultralytics turns mixed precision (AMP) off on these GPUs because it produces NaN losses
# there (ultralytics/utils/checks.py, check_amp); training then runs in FP32 and needs
# about twice the memory per batch.
NO_AMP_GPUS = re.compile(r"(1660|1650|1630|T400|T550|T600|T1000|T1200|T2000|K40m)", re.I)


@dataclass(frozen=True)
class GpuInfo:
    available: bool
    name: str = "none"
    count: int = 0
    total_gb: float | None = None
    free_gb: float | None = None
    cuda: str | None = None
    capability: str | None = None

    @property
    def amp_disabled_by_ultralytics(self) -> bool:
        return self.available and bool(NO_AMP_GPUS.search(self.name))


def cpu_name() -> str:
    """Marketing name of the CPU where the OS exposes it, else ``platform.processor()``."""
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "unknown"


def memory_gb() -> tuple[float | None, float | None]:
    """(total, available) system RAM in GiB; None where it cannot be read."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        return memory.total / 1024**3, memory.available / 1024**3
    except ImportError:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if rest.strip().endswith("kB"):
                values[key] = int(rest.split()[0]) / 1024**2
        return values.get("MemTotal"), values.get("MemAvailable")
    return None, None


def gpu_info(torch_module: Any = None) -> GpuInfo:
    """CUDA GPU 0 as PyTorch sees it. `torch_module` is injectable for tests."""
    torch = torch_module
    if torch is None:
        try:
            torch = importlib.import_module("torch")
        except ImportError:
            return GpuInfo(False, name="unknown (torch not installed)")
    if not torch.cuda.is_available():
        return GpuInfo(False, cuda=getattr(torch.version, "cuda", None))
    props = torch.cuda.get_device_properties(0)
    free = None
    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free = free_bytes / 1024**3
    except Exception:  # older drivers / builds: free memory is optional information
        free = None
    return GpuInfo(
        True,
        name=str(props.name),
        count=int(torch.cuda.device_count()),
        total_gb=props.total_memory / 1024**3,
        free_gb=free,
        cuda=torch.version.cuda,
        capability=f"{props.major}.{props.minor}",
    )


def cpu_count() -> tuple[int, int | None]:
    """(logical, physical) cores; physical needs psutil."""
    logical = os.cpu_count() or 0
    try:
        import psutil

        return logical, psutil.cpu_count(logical=False)
    except ImportError:
        return logical, None
