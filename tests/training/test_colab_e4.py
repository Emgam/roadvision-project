"""Colab E4 = colab_E1's recipe on the full training split, and nothing else.

These tests read the repository's own files: the experiment configs, the dev50 selection
list (one row per training image, with its class counts) and the split report. They fail
if the E4 config drifts from E1 in any value other than the training subset, or if the
dataset numbers the E4 plan relies on stop being true.
"""

from __future__ import annotations

import csv
import json

import pytest

from roadvision.training.acceptance import recipe_differences
from roadvision.training.config import load_train_config
from roadvision.training.sampling import repeat_factor_plan
from roadvision.utils.config import load_yaml

from .builders import REPO_ROOT

E1 = REPO_ROOT / "configs" / "train" / "colab_E1_yolo11n_dev50_640.yaml"
E4 = REPO_ROOT / "configs" / "train" / "colab_E4_yolo11n_full_640.yaml"
CLASSES = {0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack", 3: "pothole"}


def test_e4_is_e1_on_the_full_training_split_and_nothing_else() -> None:
    e1, e4 = load_train_config(E1, REPO_ROOT), load_train_config(E4, REPO_ROOT)
    assert recipe_differences(e4, e1) == {"data.train_subset": (None, "dev50")}
    assert e4.data.mode == "full" and e1.data.mode == "development:dev50"
    assert e4.experiment.name == "colab_E4_yolo11n_full_640" and e4.experiment.id == "CE4"
    assert e4.model.weights == "yolo11n.pt", "COCO-pretrained, not a continuation"
    assert e4.data.tiles is None and e4.data.split_protocol is None
    train = e4.train
    assert (train.imgsz, train.batch, train.epochs, train.patience) == (640, 16, 30, 10)
    assert (train.optimizer, train.lr0, train.lrf, train.warmup_epochs) == ("SGD", 0.01, 0.01, 3.0)
    assert (train.seed, train.deterministic, train.amp, train.close_mosaic) == (0, True, True, 10)
    assert e4.balancing == "repeat_factor"


def test_e4_has_its_own_name_so_no_other_run_folder_is_touched() -> None:
    names, ids = {}, {}
    for path in (REPO_ROOT / "configs" / "train").glob("*.yaml"):
        experiment = load_yaml(path).get("experiment") or {}
        names.setdefault(experiment.get("name"), []).append(path.name)
        ids.setdefault(experiment.get("id"), []).append(path.name)
    assert names["colab_E4_yolo11n_full_640"] == [E4.name]
    assert ids["CE4"] == [E4.name]


def _training_images() -> list[dict[str, str]]:
    path = REPO_ROOT / "data" / "subsets" / "dev50" / "selection.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_full_training_split_is_the_one_the_reports_describe() -> None:
    rows = _training_images()
    split = json.loads((REPO_ROOT / "reports" / "dataset" / "split_summary.json").read_text())
    assert len(rows) == split["splits"]["train"]["images"] == 30703
    objects = {n: sum(int(r[f"n_{n}"]) for r in rows) for n in CLASSES.values()}
    assert objects == {n: v["train"] for n, v in split["objects_by_class"].items()}
    assert sum(objects.values()) == split["splits"]["train"]["objects"] == 44001
    countries: dict[str, int] = {}
    for r in rows:
        countries[r["country"]] = countries.get(r["country"], 0) + 1
    assert countries == {c: v["train"] for c, v in split["images_by_country"].items()}
    assert sum(int(r["objects"]) == 0 for r in rows) == split["splits"]["train"]["background_images"]  # fmt: skip


@pytest.mark.parametrize(("subset", "listed"), [("dev50", 16702), ("full", 33355)])
def test_repeat_factor_sampling_lists_this_many_images_per_epoch(subset: str, listed: int) -> None:
    """dev50's 16,702 is what colab_E1 really trained on; E4's run must log 33,355."""
    rows = _training_images()
    if subset == "dev50":
        rows = [r for r in rows if r["selected"] == "true"]
    presence = [frozenset(c for c, n in CLASSES.items() if int(r[f"n_{n}"]) > 0) for r in rows]
    e4 = load_train_config(E4, REPO_ROOT)
    plan = repeat_factor_plan(
        presence,
        [r["stem"] for r in rows],
        num_classes=4,
        threshold=e4.data.sampling.threshold,
        max_repeat=e4.data.sampling.max_repeat,
        seed=e4.train.seed,
        class_names=CLASSES,
    )
    assert plan.summary["listed_images"] == listed
