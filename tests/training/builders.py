"""Small on-disk projects for the training tests: a YOLO dataset and experiment files."""

from __future__ import annotations

import copy
import csv
import io
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from roadvision.data.convert import MANIFEST_COLUMNS
from roadvision.utils.config import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


@dataclass(frozen=True)
class YoloProject:
    root: Path
    dataset_root: Path

    @property
    def dataset_yaml(self) -> Path:
        return self.dataset_root / "dataset.yaml"

    @property
    def runs(self) -> Path:
        return self.root / "runs"


def road_image(size: int, boxes: list[tuple[int, float, float, float, float]], seed: int) -> bytes:
    """Grey, noisy "asphalt" with a dark rectangle where each label says there is damage."""
    rng = np.random.default_rng(seed)
    pixels = rng.normal(120, 12, (size, size, 3)).clip(0, 255).astype(np.uint8)
    for _, cx, cy, w, h in boxes:
        x0, x1 = int((cx - w / 2) * size), int((cx + w / 2) * size)
        y0, y1 = int((cy - h / 2) * size), int((cy + h / 2) * size)
        pixels[y0:y1, x0:x1] = rng.integers(20, 50)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def build_yolo_project(
    root: Path,
    counts: dict[str, int] | None = None,
    image_size: int = 96,
) -> YoloProject:
    """A project root (pyproject.toml + configs/) holding a converted YOLO dataset."""
    counts = counts or {"train": 12, "val": 6, "test": 4}
    (root / "configs" / "train").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'synthetic'\n", encoding="utf-8")
    shutil.copyfile(REPO_ROOT / "configs" / "data.yaml", root / "configs" / "data.yaml")

    dataset = root / "data" / "processed" / "rdd2022_yolo"
    rows = []
    index = 0
    for split, count in counts.items():
        (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
        for _ in range(count):
            index += 1
            stem = f"Czech_{index:06d}"
            boxes = [
                (index % 4, 0.3, 0.3, 0.2, 0.3),
                ((index + 2) % 4, 0.7, 0.65, 0.3, 0.2),
            ]
            image = f"images/{split}/{stem}.jpg"
            label = f"labels/{split}/{stem}.txt"
            (dataset / image).write_bytes(road_image(image_size, boxes, seed=index))
            (dataset / label).write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes),
                encoding="utf-8",
            )
            rows.append(
                [split, "Czech", stem, image, label, stem, image_size, image_size,
                 image_size, image_size, "false", len(boxes)]
            )  # fmt: skip
    with (dataset / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(rows)
    spec = {"train": "images/train", "val": "images/val", "test": "images/test"}
    spec |= {"nc": len(NAMES), "names": NAMES}
    (dataset / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return YoloProject(root=root, dataset_root=dataset)


def _merge(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def write_train_config(project: YoloProject, name: str = "test.yaml", **changes: Any) -> Path:
    """The repository's smoke experiment, without subset, 3 epochs, with `changes` merged in."""
    base = load_yaml(REPO_ROOT / "configs" / "train" / "smoke.yaml")
    base["experiment"] = {"id": "T", "name": "test_run", "description": "unit test run"}
    base["data"] = {"dataset": "data/processed/rdd2022_yolo/dataset.yaml"}
    base["train"]["epochs"] = 3
    data = _merge(base, changes)
    path = project.root / "configs" / "train" / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
