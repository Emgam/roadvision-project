"""``roadvision-env``: check that this machine can run the RoadVision pipeline.

Usage::

    roadvision-env            # fast checks: Python, packages, device, git/DVC, configuration
    roadvision-env --train    # + what GPU training needs: CUDA GPU (FAIL without), the
                              #   unpacked dataset, the DVC remote, CPU and RAM
    roadvision-env --smoke    # + one real YOLO11n inference and an MLflow write/read round-trip
    roadvision-env --json     # machine-readable output (e.g. to archive with the report)

Exit code 0 means no check failed; 1 means at least one ``FAIL``.
"""

from __future__ import annotations

import argparse
import configparser
import contextlib
import importlib.metadata as metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from pydantic import ValidationError

from roadvision.utils.config import ConfigError, DataConfig, load_data_config
from roadvision.utils.hardware import GpuInfo, cpu_count, cpu_name, gpu_info, memory_gb
from roadvision.utils.paths import ProjectRootNotFoundError
from roadvision.utils.settings import Settings, get_settings

TARGET_PYTHON = (3, 11)
TOLERATED_PYTHON = {(3, 12), (3, 13)}  # hosted GPU notebooks (Colab, Kaggle)
SMOKE_WEIGHTS = Path("models/pretrained/yolo11n.pt")


class Status(StrEnum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"
    INFO = "INFO"
    SKIP = "SKIP"


@dataclass(frozen=True)
class CheckResult:
    group: str
    name: str
    status: Status
    detail: str


@dataclass(frozen=True)
class PackageSpec:
    import_name: str
    dist_names: tuple[str, ...]  # any of these distributions provides the import
    group: str


PACKAGES: tuple[PackageSpec, ...] = (
    PackageSpec("pydantic", ("pydantic",), "core"),
    PackageSpec("pydantic_settings", ("pydantic-settings",), "core"),
    PackageSpec("yaml", ("PyYAML",), "core"),
    PackageSpec("numpy", ("numpy",), "core"),
    PackageSpec("PIL", ("pillow",), "core"),
    PackageSpec("matplotlib", ("matplotlib",), "core"),
    PackageSpec(
        "cv2",
        (
            "opencv-python-headless",
            "opencv-python",
            "opencv-contrib-python",
            "opencv-contrib-python-headless",
        ),
        "core",
    ),
    PackageSpec("torch", ("torch",), "ml"),
    PackageSpec("torchvision", ("torchvision",), "ml"),
    PackageSpec("ultralytics", ("ultralytics",), "ml"),
    PackageSpec("albumentations", ("albumentations", "albumentationsx"), "ml"),
    PackageSpec("mlflow", ("mlflow",), "ml"),
    PackageSpec("onnx", ("onnx",), "ml"),
    PackageSpec("onnxruntime", ("onnxruntime", "onnxruntime-gpu"), "ml"),
    PackageSpec("pandas", ("pandas",), "ml"),
    PackageSpec("pytest", ("pytest",), "dev"),
    PackageSpec("ruff", ("ruff",), "dev"),
    PackageSpec("black", ("black",), "dev"),
    PackageSpec("dvc", ("dvc",), "dev"),
)

VersionLookup = Callable[[str], str]
SpecLookup = Callable[[str], object | None]


# --------------------------------------------------------------------------- basic checks
def check_python(version: tuple[int, ...] | None = None) -> CheckResult:
    version = tuple(version or sys.version_info[:3])
    text = ".".join(str(part) for part in version)
    if version[:2] == TARGET_PYTHON:
        return CheckResult("system", "python", Status.OK, text)
    if version[:2] in TOLERATED_PYTHON:
        return CheckResult(
            "system",
            "python",
            Status.WARN,
            f"{text}: project targets 3.11 (Docker, CI); tolerated for hosted GPU notebooks",
        )
    return CheckResult("system", "python", Status.FAIL, f"{text}: Python 3.11 is required")


def check_platform() -> CheckResult:
    return CheckResult(
        "system", "platform", Status.INFO, f"{platform.platform()} ({platform.machine()})"
    )


def _installed_versions(dist_names: Sequence[str], lookup: VersionLookup) -> dict[str, str]:
    found: dict[str, str] = {}
    for dist in dist_names:
        try:
            found[dist] = lookup(dist)
        except metadata.PackageNotFoundError:
            continue
    return found


def check_package(
    spec: PackageSpec,
    version_lookup: VersionLookup = metadata.version,
    spec_lookup: SpecLookup = importlib.util.find_spec,
) -> CheckResult:
    """Check a package is installed and importable, without importing it (fast)."""
    versions = _installed_versions(spec.dist_names, version_lookup)
    importable = spec_lookup(spec.import_name) is not None
    group = f"pkg:{spec.group}"

    if not versions and not importable:
        return CheckResult(group, spec.import_name, Status.FAIL, "not installed")
    if not importable:
        return CheckResult(
            group, spec.import_name, Status.FAIL, f"metadata found {versions} but not importable"
        )
    if not versions:
        return CheckResult(group, spec.import_name, Status.OK, "importable (version unknown)")

    detail = ", ".join(f"{dist} {ver}" for dist, ver in versions.items())
    if len(set(versions.values())) > 1:
        return CheckResult(
            group,
            spec.import_name,
            Status.WARN,
            f"{detail}: several distributions with different versions share one import; "
            "reinstall so they match",
        )
    return CheckResult(group, spec.import_name, Status.OK, detail)


def check_torch_device(require_gpu: bool = False, torch_module: object = None) -> CheckResult:
    """The training device. With `require_gpu`, no CUDA GPU is a FAIL, not a warning."""
    if torch_module is None and importlib.util.find_spec("torch") is None:
        status = Status.FAIL if require_gpu else Status.SKIP
        return CheckResult("hardware", "torch device", status, "torch not installed")
    torch = torch_module if torch_module is not None else importlib.import_module("torch")
    gpu = gpu_info(torch)
    if gpu.available:
        free = f", {gpu.free_gb:.1f} GB free" if gpu.free_gb is not None else ""
        return CheckResult(
            "hardware",
            "torch device",
            Status.OK,
            f"CUDA {gpu.cuda}: {gpu.count} GPU(s), gpu0 = {gpu.name} "
            f"({gpu.total_gb:.1f} GB{free}, compute {gpu.capability})",
        )
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return CheckResult("hardware", "torch device", Status.OK, "Apple MPS")
    build = getattr(getattr(torch, "version", None), "cuda", None)
    hint = (
        "this PyTorch build has no CUDA support: reinstall it from the CUDA index "
        "(docs/CLASSMATE_GPU_TRAINING_GUIDE.md)"
        if build is None
        else f"PyTorch is built for CUDA {build} but sees no GPU: update the NVIDIA driver"
    )
    if require_gpu:
        return CheckResult("hardware", "torch device", Status.FAIL, f"no CUDA GPU: {hint}")
    return CheckResult(
        "hardware",
        "torch device",
        Status.WARN,
        "CPU only: fine for data work and inference, too slow to train YOLO11 on RDD2022",
    )


def check_gpu_for_training(gpu: GpuInfo) -> list[CheckResult]:
    """Advice that depends on the GPU: memory per batch and mixed precision."""
    if not gpu.available:
        return []
    results = []
    if gpu.amp_disabled_by_ultralytics:
        results.append(CheckResult(
            "hardware", "mixed precision", Status.WARN,
            f"Ultralytics disables AMP on {gpu.name}: training runs in FP32 (slower, about "
            "twice the memory per batch). The run records the effective AMP as a tag.",
        ))  # fmt: skip
    if gpu.total_gb is not None and gpu.total_gb < 6:
        results.append(CheckResult(
            "hardware", "gpu memory", Status.WARN,
            f"{gpu.total_gb:.1f} GB: use the batch sizes of the dev50 configs; on CUDA out "
            "of memory, halve it with `--batch`",
        ))  # fmt: skip
    return results


def check_cpu() -> CheckResult:
    logical, physical = cpu_count()
    cores = f"{physical} cores / {logical} threads" if physical else f"{logical} threads"
    return CheckResult("hardware", "cpu", Status.INFO, f"{cpu_name()} ({cores})")


def check_memory() -> CheckResult:
    total, available = memory_gb()
    if total is None:
        return CheckResult("hardware", "ram", Status.INFO, "unknown (install psutil)")
    detail = f"{total:.1f} GB total" + (f", {available:.1f} GB available" if available else "")
    if total < 8:
        return CheckResult("hardware", "ram", Status.WARN, f"{detail}: use --workers 2 or fewer")
    return CheckResult("hardware", "ram", Status.OK, detail)


def dvc_remote(root: Path) -> tuple[str | None, str | None]:
    """(default remote name, its URL) from .dvc/config, overridden by .dvc/config.local."""
    sections: dict[str, dict[str, str]] = {}
    for path in (root / ".dvc" / "config", root / ".dvc" / "config.local"):
        if not path.is_file():
            continue
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(path, encoding="utf-8")
        for section in parser.sections():  # DVC writes ['remote "name"'], quotes included
            values = {k: v.strip().strip('"') for k, v in parser[section].items()}
            sections.setdefault(section.strip("'"), {}).update(values)
    name = sections.get("core", {}).get("remote")
    if not name:
        return None, None
    return name, sections.get(f'remote "{name}"', {}).get("url")


def check_dvc_remote(root: Path, required: bool = False) -> CheckResult:
    name, url = dvc_remote(root)
    if not name or not url:
        return CheckResult(
            "project", "dvc remote", Status.FAIL if required else Status.WARN,
            "none configured: `dvc remote add --local -d gdrive \"<shared Drive folder>\"` "
            "(docs/CLASSMATE_GPU_TRAINING_GUIDE.md)",
        )  # fmt: skip
    if "://" not in url:  # a folder (e.g. synced by Google Drive for desktop)
        folder = Path(url) if Path(url).is_absolute() else (root / ".dvc" / url)
        if not folder.is_dir():
            return CheckResult(
                "project", "dvc remote", Status.FAIL if required else Status.WARN,
                f"{name} -> {url}: folder not found (is Google Drive for desktop running, "
                "and the shared folder added to your Drive?)",
            )  # fmt: skip
    return CheckResult("project", "dvc remote", Status.OK, f"{name} -> {url}")


def check_training_dataset(config: DataConfig) -> list[CheckResult]:
    root = Path(config.processed_dir)
    results = []
    if (root / "dataset.yaml").is_file() and (root / "manifest.csv").is_file():
        results.append(CheckResult("project", "training dataset", Status.OK,
                                   f"{root} (verify it: `roadvision-data verify`)"))  # fmt: skip
    else:
        results.append(CheckResult(
            "project", "training dataset", Status.FAIL,
            f"{root} missing: `dvc pull package`, then "
            "`roadvision-data restore --archive data/export/rdd2022_yolo.zip`",
        ))  # fmt: skip
    for name in config.subsets:
        present = (Path(config.subsets_dir) / name / "selection.csv").is_file()
        results.append(CheckResult(
            "project", f"subset {name}", Status.OK if present else Status.FAIL,
            "selection present" if present else "missing: `git pull` (it is committed)",
        ))  # fmt: skip
    return results


def check_onnxruntime() -> CheckResult:
    if importlib.util.find_spec("onnxruntime") is None:
        return CheckResult("hardware", "onnxruntime", Status.SKIP, "onnxruntime not installed")
    import onnxruntime

    providers = ", ".join(onnxruntime.get_available_providers())
    return CheckResult("hardware", "onnxruntime", Status.OK, f"providers: {providers}")


def check_executable(name: str, args: Sequence[str] = ("--version",)) -> CheckResult:
    executable = shutil.which(name)
    if executable is None:
        return CheckResult("tools", name, Status.FAIL, "not found on PATH")
    try:
        completed = subprocess.run(
            [executable, *args], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult("tools", name, Status.FAIL, f"failed to run: {exc}")
    output = (completed.stdout or completed.stderr).strip().splitlines()
    if completed.returncode != 0:
        return CheckResult("tools", name, Status.FAIL, f"exit code {completed.returncode}")
    return CheckResult("tools", name, Status.OK, output[0] if output else "available")


# --------------------------------------------------------------------------- project checks
def _presence(name: str, present: bool, missing_status: Status, hint: str) -> CheckResult:
    if present:
        return CheckResult("project", name, Status.OK, "found")
    return CheckResult("project", name, missing_status, hint)


def check_repository(root: Path) -> list[CheckResult]:
    return [
        _presence("git repository", (root / ".git").exists(), Status.WARN, "run: git init -b main"),
        _presence("dvc repository", (root / ".dvc").is_dir(), Status.WARN, "run: dvc init"),
        _presence(".env", (root / ".env").is_file(), Status.INFO, "absent, defaults in use"),
    ]


def check_data_config(settings: Settings) -> tuple[CheckResult, DataConfig | None]:
    try:
        config = load_data_config(settings=settings)
    except ConfigError as exc:
        return CheckResult("project", "data config", Status.FAIL, str(exc)), None
    codes = ", ".join(f"{c.code}->{c.id}" for c in config.classes)
    split = config.split
    detail = (
        f"{config.name}: {config.num_classes} classes ({codes}); "
        f"split {split.train}/{split.val}/{split.test} seed={split.seed}"
    )
    return CheckResult("project", "data config", Status.OK, detail), config


def check_dataset_presence(config: DataConfig) -> CheckResult:
    present = [c for c in config.countries if (config.raw_dir / c).is_dir()]
    total = len(config.countries)
    if len(present) == total:
        return CheckResult("project", "raw dataset", Status.OK, f"all {total} sub-datasets present")
    missing = sorted(set(config.countries) - set(present))
    return CheckResult(
        "project",
        "raw dataset",
        Status.INFO,
        f"{len(present)}/{total} sub-datasets in {config.raw_dir} (run `dvc repro`); "
        f"missing: {', '.join(missing)}",
    )


# --------------------------------------------------------------------------- smoke tests
def smoke_yolo(root: Path) -> CheckResult:
    """Run COCO-pretrained YOLO11n on Ultralytics' sample image.

    This proves torch + Ultralytics + weight download work on this machine. It says nothing
    about road-damage performance.
    """
    try:
        from ultralytics import YOLO
        from ultralytics.utils import ASSETS
    except ImportError as exc:
        return CheckResult("smoke", "yolo11n inference", Status.FAIL, f"import failed: {exc}")

    weights = root / SMOKE_WEIGHTS
    weights.parent.mkdir(parents=True, exist_ok=True)
    image = str(ASSETS / "bus.jpg")
    try:
        model = YOLO(str(weights))  # downloads the weights to `weights` if absent
        model.predict(source=image, imgsz=640, verbose=False)  # warm-up
        start = time.perf_counter()
        results = model.predict(source=image, imgsz=640, verbose=False)
        elapsed_ms = (time.perf_counter() - start) * 1000
    except Exception as exc:  # a smoke test reports every failure instead of crashing
        return CheckResult(
            "smoke", "yolo11n inference", Status.FAIL, f"{type(exc).__name__}: {exc}"
        )

    detections = len(results[0].boxes)
    if detections == 0:
        return CheckResult(
            "smoke",
            "yolo11n inference",
            Status.FAIL,
            "ran, but found nothing on bus.jpg (people and a bus are expected)",
        )
    return CheckResult(
        "smoke",
        "yolo11n inference",
        Status.OK,
        f"COCO weights on bus.jpg: {detections} detections, predict() {elapsed_ms:.0f} ms "
        f"on {model.device}",
    )


def smoke_mlflow() -> CheckResult:
    """Log a run to a throw-away SQLite store and read it back. Never touches the real store."""
    try:
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        return CheckResult("smoke", "mlflow round-trip", Status.FAIL, f"import failed: {exc}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
        try:
            with contextlib.chdir(tmp_path):  # anything MLflow writes relatively lands here
                client = MlflowClient(tracking_uri=uri)
                experiment_id = client.create_experiment(
                    "roadvision-smoke", artifact_location=(tmp_path / "artifacts").as_uri()
                )
                run_id = client.create_run(experiment_id).info.run_id
                client.log_param(run_id, "check", "phase1")
                client.log_metric(run_id, "value", 1.0)
                client.set_terminated(run_id)
                stored = client.get_run(run_id).data
        except Exception as exc:  # a smoke test reports every failure instead of crashing
            return CheckResult(
                "smoke", "mlflow round-trip", Status.FAIL, f"{type(exc).__name__}: {exc}"
            )

    if stored.params.get("check") != "phase1" or stored.metrics.get("value") != 1.0:
        return CheckResult("smoke", "mlflow round-trip", Status.FAIL, "values did not round-trip")
    return CheckResult(
        "smoke", "mlflow round-trip", Status.OK, "run logged and read back (SQLite backend)"
    )


# --------------------------------------------------------------------------- orchestration
def run_checks(*, smoke: bool = False, train: bool = False) -> list[CheckResult]:
    results = [check_python(), check_platform()]
    if train:
        results += [check_cpu(), check_memory()]
    results += [check_package(spec) for spec in PACKAGES]
    results += [check_torch_device(require_gpu=train), check_onnxruntime()]
    if train:
        results += check_gpu_for_training(gpu_info())
    results += [check_executable("git"), check_executable("dvc")]

    try:
        settings = get_settings()
    except (ValidationError, ProjectRootNotFoundError) as exc:
        results.append(CheckResult("project", "settings", Status.FAIL, str(exc)))
        if smoke:
            results.append(CheckResult("smoke", "smoke tests", Status.SKIP, "settings invalid"))
        return results

    results.append(
        CheckResult(
            "project",
            "settings",
            Status.OK,
            f"root={settings.project_root} log={settings.log_level}/{settings.log_format} "
            f"mlflow={settings.remote_tracking_uri or settings.mlflow_path}",
        )
    )
    results += check_repository(settings.project_root)
    if train:
        results.append(check_dvc_remote(settings.project_root))
    config_result, config = check_data_config(settings)
    results.append(config_result)
    if config is not None:
        results += check_training_dataset(config) if train else [check_dataset_presence(config)]
    if smoke:
        results += [smoke_yolo(settings.project_root), smoke_mlflow()]
    return results


def exit_code(results: Sequence[CheckResult]) -> int:
    return 1 if any(r.status is Status.FAIL for r in results) else 0


def render_table(results: Sequence[CheckResult]) -> str:
    name_width = max(len(r.name) for r in results)
    group_width = max(len(r.group) for r in results)
    lines = ["RoadVision environment check", "=" * 28]
    for r in results:
        lines.append(
            f"[{r.status:^4}] {r.group:<{group_width}}  {r.name:<{name_width}}  {r.detail}"
        )
    counts = {status: sum(r.status is status for r in results) for status in Status}
    summary = ", ".join(f"{counts[s]} {s}" for s in Status if counts[s])
    verdict = "READY" if exit_code(results) == 0 else "NOT READY (fix FAIL rows)"
    lines += ["", f"Summary: {summary} -> {verdict}"]
    return "\n".join(lines)


def render_json(results: Sequence[CheckResult]) -> str:
    return json.dumps(
        {"ready": exit_code(results) == 0, "results": [asdict(r) for r in results]}, indent=2
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="roadvision-env", description="Check that this machine can run RoadVision."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="also run one YOLO11n inference (downloads ~6 MB of weights) and an MLflow round-trip",
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    parser.add_argument(
        "--train",
        action="store_true",
        help="check this machine can train: CUDA GPU required, dataset, DVC remote, CPU, RAM",
    )
    args = parser.parse_args(argv)

    if args.train:
        results = run_checks(smoke=args.smoke, train=True)
    else:
        results = run_checks(smoke=args.smoke)
    print(render_json(results) if args.json else render_table(results))
    return exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
