from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from roadvision.training.config import TrainConfig, config_sha256, load_train_config
from roadvision.utils.config import ConfigError

from .builders import REPO_ROOT

EXPERIMENTS = sorted((REPO_ROOT / "configs" / "train").glob("*.yaml"))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
def test_repository_experiments_are_valid(path: Path) -> None:
    config = load_train_config(path, REPO_ROOT)
    assert config.experiment.name
    assert config.data.dataset == Path("data/processed/rdd2022_yolo/dataset.yaml")


def test_baseline_is_experiment_a_with_yolo11n() -> None:
    config = load_train_config(Path("configs/train/yolo11n_baseline.yaml"), REPO_ROOT)
    assert config.experiment.id == "A"
    assert config.model.weights == "yolo11n.pt"
    assert config.data.subset is None
    assert config.train.optimizer == "SGD"  # "auto" would ignore lr0 and momentum
    assert config.train.imgsz == 640


def test_experiment_names_are_unique() -> None:
    names = [load_train_config(p, REPO_ROOT).experiment.name for p in EXPERIMENTS]
    assert len(names) == len(set(names))


def raw(**changes: object) -> dict:
    data = yaml.safe_load((REPO_ROOT / "configs/train/smoke.yaml").read_text(encoding="utf-8"))
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        data[section][key] = value
    return data


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"train__imgsz": 600}, "multiple of 32"),
        ({"train__optimizer": "auto"}, "optimizer"),
        ({"train__lr0": 0}, "lr0"),
        ({"model__weights": "yolo11n.onnx"}, ".pt"),
        ({"augmentation__perspective": 0.01}, "perspective"),
        ({"augmentation__albumentations": "strong"}, "albumentations"),
        ({"train__lr": 0.01}, "train.lr\n  Extra inputs"),  # typo: unknown keys rejected
        ({"experiment__name": "a b"}, "name"),
    ],
)
def test_invalid_values_are_rejected(changes: dict, message: str, tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw(**changes)), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_train_config(path, tmp_path)


def test_ultralytics_args_map_albumentations_choice() -> None:
    default = TrainConfig.model_validate(raw())
    off = TrainConfig.model_validate(raw(augmentation__albumentations="off"))
    assert "albumentations" not in default.ultralytics_args()
    assert "augmentations" not in default.ultralytics_args()
    assert off.ultralytics_args()["augmentations"] == []
    assert off.ultralytics_args()["mosaic"] == 1.0


def test_flat_params_cover_every_setting() -> None:
    config = TrainConfig.model_validate(raw(augmentation__albumentations="off"))
    params = config.flat_params()
    assert params["train.lr0"] == "0.01"
    assert params["augmentation.albumentations"] == "off"
    assert params["data.subset.train"] == "64"
    assert params["experiment.id"] == "smoke"
    assert (
        params["data.dataset"] == "data/processed/rdd2022_yolo/dataset.yaml"
    )  # "/" on Windows too
    counted = sum(len(v) for k, v in raw().items() if k in ("train", "augmentation"))
    assert (
        sum(k.startswith(("train.", "augmentation.")) for k in params) == counted + 2
    )  # +plots, cls_pw


def test_config_hash_follows_the_file_content(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("a: 1\n", encoding="utf-8")
    first = config_sha256(path)
    path.write_text("a: 2\n", encoding="utf-8")
    assert config_sha256(path) != first
    assert len(first) == 64


def test_every_argument_is_known_to_ultralytics() -> None:
    """Checked against the installed Ultralytics (skipped where it is not installed)."""
    pytest.importorskip("ultralytics")
    from ultralytics.cfg import DEFAULT_CFG_DICT

    for path in EXPERIMENTS:
        args = load_train_config(path, REPO_ROOT).ultralytics_args()
        unknown = set(args) - set(DEFAULT_CFG_DICT) - {"augmentations"}
        assert not unknown, (path.name, unknown)
