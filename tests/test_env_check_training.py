"""`roadvision-env --train`: GPU, memory, CPU, dataset and DVC remote checks (no GPU needed)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from roadvision.utils import env_check, hardware
from roadvision.utils.config import DataConfig, load_yaml
from roadvision.utils.env_check import (
    Status,
    check_cpu,
    check_dvc_remote,
    check_gpu_for_training,
    check_memory,
    check_torch_device,
    check_training_dataset,
    dvc_remote,
)
from roadvision.utils.hardware import GpuInfo, gpu_info

REPO = Path(__file__).resolve().parents[1]


def fake_torch(name: str | None, total_gb: float = 4.0, free_gb: float = 3.6, cuda: str | None = "12.6"):  # fmt: skip
    """Just enough of torch for the checks: a CUDA GPU called `name`, or none."""
    props = SimpleNamespace(name=name, total_memory=int(total_gb * 1024**3), major=7, minor=5)
    return SimpleNamespace(
        version=SimpleNamespace(cuda=cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        cuda=SimpleNamespace(
            is_available=lambda: name is not None,
            device_count=lambda: 1,
            get_device_properties=lambda i: props,
            mem_get_info=lambda i: (int(free_gb * 1024**3), int(total_gb * 1024**3)),
        ),
    )


def test_gpu_info_reports_name_memory_and_cuda() -> None:
    gpu = gpu_info(fake_torch("NVIDIA GeForce GTX 1650"))
    assert gpu.available and gpu.name == "NVIDIA GeForce GTX 1650"
    assert gpu.total_gb == pytest.approx(4.0) and gpu.free_gb == pytest.approx(3.6)
    assert gpu.cuda == "12.6" and gpu.capability == "7.5"
    assert gpu.amp_disabled_by_ultralytics


def test_a_gpu_passes_the_training_check() -> None:
    result = check_torch_device(
        require_gpu=True, torch_module=fake_torch("NVIDIA GeForce RTX 3060", 12)
    )
    assert result.status is Status.OK
    assert "RTX 3060" in result.detail and "12.0 GB" in result.detail and "free" in result.detail


def test_no_gpu_fails_the_training_check_and_says_why() -> None:
    cpu_build = check_torch_device(require_gpu=True, torch_module=fake_torch(None, cuda=None))
    assert cpu_build.status is Status.FAIL and "no CUDA support" in cpu_build.detail
    no_driver = check_torch_device(require_gpu=True, torch_module=fake_torch(None, cuda="12.6"))
    assert no_driver.status is Status.FAIL and "driver" in no_driver.detail
    # outside --train, a CPU-only machine is fine for data work: a warning only
    assert check_torch_device(torch_module=fake_torch(None)).status is Status.WARN


def test_gtx_1650_gets_amp_and_memory_advice() -> None:
    advice = check_gpu_for_training(gpu_info(fake_torch("NVIDIA GeForce GTX 1650", 4)))
    names = {r.name: r for r in advice}
    assert (
        names["mixed precision"].status is Status.WARN and "FP32" in names["mixed precision"].detail
    )
    assert names["gpu memory"].status is Status.WARN and "--batch" in names["gpu memory"].detail
    assert check_gpu_for_training(gpu_info(fake_torch("NVIDIA GeForce RTX 3090", 24))) == []
    assert check_gpu_for_training(GpuInfo(False)) == []


def test_memory_and_cpu_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env_check, "memory_gb", lambda: (15.8, 9.1))
    assert check_memory().status is Status.OK and "15.8 GB total" in check_memory().detail
    monkeypatch.setattr(env_check, "memory_gb", lambda: (6.0, 2.0))
    assert check_memory().status is Status.WARN
    monkeypatch.setattr(env_check, "memory_gb", lambda: (None, None))
    assert check_memory().status is Status.INFO
    monkeypatch.setattr(env_check, "cpu_name", lambda: "Intel(R) Core(TM) i7-10750H")
    monkeypatch.setattr(env_check, "cpu_count", lambda: (12, 6))
    assert check_cpu().detail == "Intel(R) Core(TM) i7-10750H (6 cores / 12 threads)"


def test_real_hardware_probes_never_raise() -> None:
    assert hardware.cpu_name()
    total, _available = hardware.memory_gb()
    assert total is None or total > 0
    assert hardware.cpu_count()[0] >= 1


def write_dvc(root: Path, config: str, local: str | None = None) -> None:
    (root / ".dvc").mkdir(parents=True, exist_ok=True)
    (root / ".dvc" / "config").write_text(config, encoding="utf-8")
    if local is not None:
        (root / ".dvc" / "config.local").write_text(local, encoding="utf-8")


def test_dvc_remote_comes_from_the_local_config(tmp_path: Path) -> None:
    write_dvc(tmp_path, '[cache]\n    type = "hardlink,symlink"\n')
    assert dvc_remote(tmp_path) == (None, None)
    assert check_dvc_remote(tmp_path).status is Status.WARN
    assert check_dvc_remote(tmp_path, required=True).status is Status.FAIL

    folder = tmp_path / "Google Drive" / "roadvision-dvc 100%"
    write_dvc(tmp_path, '[cache]\n    type = "hardlink,symlink"\n',
              f"[core]\n    remote = gdrive\n['remote \"gdrive\"']\n    url = {folder}\n")  # fmt: skip
    assert dvc_remote(tmp_path) == ("gdrive", str(folder))
    missing = check_dvc_remote(tmp_path)
    assert missing.status is Status.WARN and "Google Drive for desktop" in missing.detail
    folder.mkdir(parents=True)
    assert check_dvc_remote(tmp_path).status is Status.OK


def test_cloud_remote_urls_are_not_checked_as_folders(tmp_path: Path) -> None:
    write_dvc(
        tmp_path, "[core]\n    remote = s3\n['remote \"s3\"']\n    url = s3://bucket/roadvision\n"
    )
    assert check_dvc_remote(tmp_path).status is Status.OK


def test_training_dataset_check(tmp_path: Path) -> None:
    config = DataConfig.model_validate(load_yaml(REPO / "configs" / "data.yaml")).with_root(
        tmp_path
    )
    results = {r.name: r for r in check_training_dataset(config)}
    assert results["training dataset"].status is Status.FAIL
    assert "dvc pull package" in results["training dataset"].detail
    assert results["subset dev50"].status is Status.FAIL

    dataset = Path(config.processed_dir)
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text("names: {0: a}\n", encoding="utf-8")
    (dataset / "manifest.csv").write_text("split\n", encoding="utf-8")
    (Path(config.subsets_dir) / "dev50").mkdir(parents=True)
    (Path(config.subsets_dir) / "dev50" / "selection.csv").write_text("stem\n", encoding="utf-8")
    assert all(r.status is Status.OK for r in check_training_dataset(config))


def test_train_flag_runs_the_training_checks(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    seen = {}

    def fake_run_checks(smoke: bool = False, train: bool = False) -> list:
        seen.update(smoke=smoke, train=train)
        return [env_check.CheckResult("hardware", "torch device", Status.FAIL, "no CUDA GPU")]

    monkeypatch.setattr(env_check, "run_checks", fake_run_checks)
    assert env_check.main(["--train"]) == 1
    assert seen == {"smoke": False, "train": True}
    assert "NOT READY" in capsys.readouterr().out
