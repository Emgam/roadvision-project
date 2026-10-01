"""VOC -> YOLO conversion: the ``convert`` pipeline stage.

Input: the validated tables (``images.csv``, ``objects.csv``) and the raw images.
Output: an Ultralytics-ready dataset::

    data/processed/rdd2022_yolo/
    ├── dataset.yaml                 # train/val/test folders and class names
    ├── manifest.csv                 # one row per image: split, country, group, sizes
    ├── images/{train,val,test}/<stem>.jpg
    └── labels/{train,val,test}/<stem>.txt

Raw data is never modified. Images are copied byte for byte, except those larger than
``conversion.max_long_side``, which are downscaled once (labels are normalised, so they
do not change).
"""

from __future__ import annotations

import csv
import multiprocessing
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from roadvision.data.split import (
    SPLITS,
    GroupingStats,
    SplitItem,
    assign_splits,
    build_groups,
    combine_pairs,
    leakage_audit,
    pairs_by_distance,
    sequence_similarity,
)
from roadvision.data.validate import IssueCode
from roadvision.data.yolo import YoloBox, voc_to_yolo, write_labels
from roadvision.utils.config import DataConfig
from roadvision.utils.log import get_logger
from roadvision.utils.paths import remove_tree, write_text_lf

logger = get_logger(__name__)

MANIFEST_COLUMNS = (
    "split",
    "country",
    "stem",
    "image",
    "label",
    "group",
    "width",
    "height",
    "stored_width",
    "stored_height",
    "resized",
    "n_objects",
)


class ConversionError(RuntimeError):
    """The inputs of the conversion are missing or inconsistent."""


# --------------------------------------------------------------------------- input tables
@dataclass(frozen=True, slots=True)
class ImageRow:
    country: str
    stem: str
    image_file: str
    width: int | None
    height: int | None
    md5: str
    dhash: str
    usable: bool
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ObjectRow:
    country: str
    stem: str
    index: int
    label: str
    class_id: int | None
    box: tuple[float, float, float, float] | None
    valid: bool
    issues: tuple[str, ...]


def _read_csv(path: Path) -> Iterator[dict[str, str]]:
    if not path.is_file():
        raise ConversionError(f"{path} not found. Run `roadvision-data validate` first.")
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def _int(text: str) -> int | None:
    return int(text) if text else None


def _codes(text: str) -> tuple[str, ...]:
    return tuple(code for code in text.split(";") if code)


def load_images(path: Path) -> list[ImageRow]:
    return [
        ImageRow(
            country=row["country"],
            stem=row["stem"],
            image_file=row["image_file"],
            width=_int(row["width"]),
            height=_int(row["height"]),
            md5=row["md5"],
            dhash=row["dhash"],
            usable=row["usable"] == "true",
            issues=_codes(row["issues"]),
        )
        for row in _read_csv(path)
    ]


def load_objects(path: Path) -> dict[tuple[str, str], list[ObjectRow]]:
    objects: dict[tuple[str, str], list[ObjectRow]] = {}
    for row in _read_csv(path):
        coords = [row[k] for k in ("xmin", "ymin", "xmax", "ymax")]
        box = tuple(float(c) for c in coords) if all(coords) else None
        obj = ObjectRow(
            country=row["country"],
            stem=row["stem"],
            index=int(row["index"]),
            label=row["label"],
            class_id=_int(row["class_id"]),
            box=box,  # type: ignore[arg-type]
            valid=row["valid"] == "true",
            issues=_codes(row["issues"]),
        )
        objects.setdefault((obj.country, obj.stem), []).append(obj)
    for rows in objects.values():
        rows.sort(key=lambda o: o.index)
    return objects


# --------------------------------------------------------------------------- selection
@dataclass
class Selection:
    images: list[ImageRow]
    labels: dict[tuple[str, str], list[YoloBox]]
    excluded: list[tuple[str, str, str]]  # (country, stem, reason)
    dropped_objects: Counter[str] = field(default_factory=Counter)
    kept_objects: int = 0
    clipped_objects: int = 0


def _drop_reason(obj: ObjectRow) -> str | None:
    if IssueCode.DUPLICATE_BOX in obj.issues:
        return "duplicate_box"
    if obj.valid and obj.class_id is not None and obj.box is not None:
        return None
    if obj.label and IssueCode.UNKNOWN_LABEL in obj.issues:
        return f"unknown_label:{obj.label}"
    problems = [c for c in obj.issues if c != IssueCode.UNKNOWN_LABEL]
    return f"invalid:{problems[0] if problems else 'unknown'}"


def select_dataset(
    images: Sequence[ImageRow],
    objects: dict[tuple[str, str], list[ObjectRow]],
    config: DataConfig,
) -> Selection:
    """Decide which images and objects enter the dataset, and convert the boxes."""
    unknown = sorted(set(config.conversion.exclude_image_issues) - {c.value for c in IssueCode})
    if unknown:
        raise ConversionError(f"conversion.exclude_image_issues has unknown codes: {unknown}")
    excluded_codes = set(config.conversion.exclude_image_issues)
    country_rank = {c: k for k, c in enumerate(config.country_names)}

    selection = Selection(images=[], labels={}, excluded=[])
    for image in sorted(images, key=lambda r: (country_rank.get(r.country, 99), r.stem)):
        key = (image.country, image.stem)
        rows = objects.get(key, [])
        reason = None
        if not image.usable or image.width is None or image.height is None:
            reason = "unusable:" + ",".join(image.issues or ("unknown",))
        elif matched := sorted(excluded_codes & set(image.issues)):
            reason = "excluded:" + ",".join(matched)
        if reason is not None:
            selection.excluded.append((image.country, image.stem, reason))
            selection.dropped_objects["image_excluded"] += len(rows)
            continue

        boxes: list[YoloBox] = []
        for obj in rows:
            drop = _drop_reason(obj)
            if drop is None:
                assert obj.class_id is not None and obj.box is not None
                yolo, clipped = voc_to_yolo(obj.class_id, obj.box, image.width, image.height)
                if yolo is None:
                    drop = "invalid:outside_image"
                else:
                    boxes.append(yolo)
                    selection.clipped_objects += clipped
            if drop is not None:
                selection.dropped_objects[drop] += 1
        selection.images.append(image)
        selection.labels[key] = boxes
        selection.kept_objects += len(boxes)
    return selection


# --------------------------------------------------------------------------- image writing
@dataclass(frozen=True, slots=True)
class ImageTask:
    source: Path
    target: Path
    expected_size: tuple[int, int]
    max_long_side: int | None
    jpeg_quality: int


def materialize_image(task: ImageTask) -> tuple[int, int, bool]:
    """Copy one image, or downscale it if it is too large. Returns (width, height, resized)."""
    with Image.open(task.source) as image:
        size = image.size
        if size != task.expected_size:
            raise ConversionError(
                f"{task.source} is {size[0]}x{size[1]} but was validated as "
                f"{task.expected_size[0]}x{task.expected_size[1]}. Run validation again."
            )
        limit = task.max_long_side
        if limit is None or max(size) <= limit:
            shutil.copyfile(task.source, task.target)
            return size[0], size[1], False
        scale = limit / max(size)
        new_size = (max(1, round(size[0] * scale)), max(1, round(size[1] * scale)))
        image.draft("RGB", new_size)  # JPEG: decode directly at a reduced scale (faster)
        resized = image.convert("RGB").resize(new_size, Image.Resampling.LANCZOS)
    if task.target.suffix.lower() == ".png":
        resized.save(task.target, "PNG")
    else:  # EXIF is not carried over; orientation-tagged images are excluded upstream
        resized.save(task.target, "JPEG", quality=task.jpeg_quality)
    return new_size[0], new_size[1], True


def _parallel_map(tasks: Sequence[ImageTask], workers: int) -> Iterable[tuple[int, int, bool]]:
    if workers <= 1 or len(tasks) < 2:
        yield from map(materialize_image, tasks)
        return
    context = multiprocessing.get_context("spawn")  # same behaviour on Windows and Linux
    chunksize = max(1, min(64, len(tasks) // (workers * 8)))
    with ProcessPoolExecutor(max_workers=min(workers, 61), mp_context=context) as executor:
        yield from executor.map(materialize_image, tasks, chunksize=chunksize)


# --------------------------------------------------------------------------- orchestration
@dataclass(frozen=True, slots=True)
class DatasetEntry:
    split: str
    country: str
    stem: str
    image: str  # relative to the dataset root, "/"-separated
    label: str
    group: str
    width: int
    height: int
    stored_width: int
    stored_height: int
    resized: bool
    class_counts: tuple[int, ...]

    @property
    def n_objects(self) -> int:
        return sum(self.class_counts)


@dataclass
class ConversionResult:
    root: Path
    entries: list[DatasetEntry]
    selection: Selection
    grouping: GroupingStats
    audit: dict[str, int]
    sequence: dict[str, dict[str, float | bool]]
    near_duplicates: np.ndarray  # (k, 3): entry index i, entry index j, dHash distance
    near_duplicates_by_distance: dict[str, dict[str, int]]


def _class_counts(boxes: Sequence[YoloBox], num_classes: int) -> tuple[int, ...]:
    counts = Counter(box.class_id for box in boxes)
    return tuple(counts.get(k, 0) for k in range(num_classes))


def write_dataset_yaml(path: Path, config: DataConfig) -> None:
    content = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": config.num_classes,
        "names": config.class_names,
    }
    header = (
        "# Ultralytics dataset definition, generated by `roadvision-data convert`.\n"
        "# Do not edit: re-run the command. There is no `path` key on purpose: Ultralytics\n"
        "# then uses the folder containing this file as the dataset root.\n"
    )
    write_text_lf(path, header + yaml.safe_dump(content, sort_keys=False))


def write_manifest(path: Path, entries: Sequence[DatasetEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for e in entries:
            writer.writerow(
                [
                    e.split,
                    e.country,
                    e.stem,
                    e.image,
                    e.label,
                    e.group,
                    e.width,
                    e.height,
                    e.stored_width,
                    e.stored_height,
                    "true" if e.resized else "false",
                    e.n_objects,
                ]
            )


def convert_dataset(config: DataConfig, workers: int = 1) -> ConversionResult:
    """Run the whole conversion. The output folder is rebuilt from scratch."""
    interim = Path(config.interim_dir)
    images = load_images(interim / "images.csv")
    objects = load_objects(interim / "objects.csv")
    selection = select_dataset(images, objects, config)
    if not selection.images:
        raise ConversionError("no usable images to convert")
    logger.info(
        f"selected {len(selection.images)} images and {selection.kept_objects} objects; "
        f"excluded {len(selection.excluded)} images"
    )

    num_classes = config.num_classes
    items = [
        SplitItem(
            country=image.country,
            stem=image.stem,
            md5=image.md5,
            dhash=image.dhash,
            class_counts=_class_counts(selection.labels[(image.country, image.stem)], num_classes),
        )
        for image in selection.images
    ]
    split_config = config.split
    group_of, grouping, pairs = build_groups(
        items,
        split_config.block_size,
        split_config.near_duplicate_max_distance,
        split_config.max_group_size,
    )
    split_of = assign_splits(
        items, group_of, split_config.ratios, split_config.seed, config.country_names, num_classes
    )
    audit = leakage_audit(items, split_of, group_of, pairs)
    if audit["groups_spanning_splits"] or audit["identical_images_spanning_splits"]:
        raise ConversionError(f"split invariant violated: {audit}")  # cannot happen by design
    logger.info(
        f"{grouping.groups} groups (largest {grouping.largest_group} images); "
        + ", ".join(f"{s}: {split_of.count(s)}" for s in SPLITS)
    )

    root = Path(config.processed_dir)
    remove_tree(root)
    for split in SPLITS:
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)

    tasks = []
    for image, split in zip(selection.images, split_of, strict=True):
        suffix = Path(image.image_file).suffix.lower()
        assert image.width is not None and image.height is not None
        tasks.append(
            ImageTask(
                source=Path(config.raw_dir) / image.image_file,
                target=root / "images" / split / f"{image.stem}{suffix}",
                expected_size=(image.width, image.height),
                max_long_side=config.conversion.max_long_side,
                jpeg_quality=config.conversion.jpeg_quality,
            )
        )

    entries: list[DatasetEntry] = []
    step = max(1, len(tasks) // 10)
    results = _parallel_map(tasks, workers)
    for done, (task, image, split, group, item, stored) in enumerate(
        zip(tasks, selection.images, split_of, group_of, items, results, strict=True), 1
    ):
        label_path = root / "labels" / split / f"{image.stem}.txt"
        write_labels(label_path, selection.labels[(image.country, image.stem)])
        assert image.width is not None and image.height is not None
        entries.append(
            DatasetEntry(
                split=split,
                country=image.country,
                stem=image.stem,
                image=task.target.relative_to(root).as_posix(),
                label=label_path.relative_to(root).as_posix(),
                group=group,
                width=image.width,
                height=image.height,
                stored_width=stored[0],
                stored_height=stored[1],
                resized=stored[2],
                class_counts=item.class_counts,
            )
        )
        if done % step == 0 or done == len(tasks):
            logger.info(f"wrote {done}/{len(tasks)} images ({100 * done // len(tasks)}%)")

    write_dataset_yaml(root / "dataset.yaml", config)
    write_manifest(root / "manifest.csv", entries)
    near_duplicates = combine_pairs(pairs)  # entries follow the order of `items`
    return ConversionResult(
        root=root,
        entries=entries,
        selection=selection,
        grouping=grouping,
        audit=audit,
        sequence=sequence_similarity(items),
        near_duplicates=near_duplicates,
        near_duplicates_by_distance=pairs_by_distance(near_duplicates, split_of),
    )
