"""Dataset validation: pair images with annotations and check both.

Nothing is modified or deleted here. Every problem becomes an :class:`Issue` with a code
and a severity, and every image and object becomes a record. The conversion step (Phase 3)
decides what to exclude, repair or clip from these records.
"""

from __future__ import annotations

import multiprocessing
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from roadvision.data.images import ImageInfo, ImageReadError, inspect_image
from roadvision.data.voc import VocAnnotation, VocObject, VocParseError, parse_voc
from roadvision.utils.config import DataConfig
from roadvision.utils.log import get_logger

logger = get_logger(__name__)


class Severity(StrEnum):
    ERROR = "error"  # the image or object cannot be used as is
    WARNING = "warning"  # usable, but needs an explicit decision in the conversion
    INFO = "info"  # worth knowing, no action needed


class IssueCode(StrEnum):
    # image / file level
    IMAGE_UNREADABLE = "image_unreadable"
    IMAGE_TRUNCATED = "image_truncated"
    MISSING_ANNOTATION = "missing_annotation"
    MISSING_IMAGE = "missing_image"
    AMBIGUOUS_IMAGE = "ambiguous_image"
    ANNOTATION_UNPARSEABLE = "annotation_unparseable"
    SIZE_MISMATCH = "size_mismatch"
    SIZE_MISSING = "size_missing"
    JPEG_MISSING_EOI = "jpeg_missing_eoi"
    EXIF_ROTATED = "exif_rotated"
    NON_RGB_MODE = "non_rgb_mode"
    DUPLICATE_IMAGE = "duplicate_image"
    FILENAME_FIELD_MISMATCH = "filename_field_mismatch"
    UNEXPECTED_FILE = "unexpected_file"
    NO_OBJECTS = "no_objects"
    COUNT_MISMATCH = "count_mismatch"
    # object level
    MISSING_LABEL = "missing_label"
    MISSING_BNDBOX = "missing_bndbox"
    INVALID_COORDINATES = "invalid_coordinates"
    UNKNOWN_LABEL = "unknown_label"
    DEGENERATE_BOX = "degenerate_box"
    OUTSIDE_IMAGE = "outside_image"
    OUT_OF_BOUNDS = "out_of_bounds"
    TINY_BOX = "tiny_box"
    DUPLICATE_BOX = "duplicate_box"


SEVERITY: dict[IssueCode, Severity] = {
    IssueCode.IMAGE_UNREADABLE: Severity.ERROR,
    IssueCode.IMAGE_TRUNCATED: Severity.ERROR,
    IssueCode.MISSING_ANNOTATION: Severity.ERROR,
    IssueCode.MISSING_IMAGE: Severity.ERROR,
    IssueCode.AMBIGUOUS_IMAGE: Severity.ERROR,
    IssueCode.ANNOTATION_UNPARSEABLE: Severity.ERROR,
    IssueCode.SIZE_MISMATCH: Severity.WARNING,
    IssueCode.SIZE_MISSING: Severity.INFO,
    IssueCode.JPEG_MISSING_EOI: Severity.WARNING,
    IssueCode.EXIF_ROTATED: Severity.WARNING,
    IssueCode.NON_RGB_MODE: Severity.WARNING,
    IssueCode.DUPLICATE_IMAGE: Severity.WARNING,
    IssueCode.FILENAME_FIELD_MISMATCH: Severity.INFO,
    IssueCode.UNEXPECTED_FILE: Severity.INFO,
    IssueCode.NO_OBJECTS: Severity.INFO,
    IssueCode.COUNT_MISMATCH: Severity.WARNING,
    IssueCode.MISSING_LABEL: Severity.ERROR,
    IssueCode.MISSING_BNDBOX: Severity.ERROR,
    IssueCode.INVALID_COORDINATES: Severity.ERROR,
    IssueCode.UNKNOWN_LABEL: Severity.INFO,
    IssueCode.DEGENERATE_BOX: Severity.ERROR,
    IssueCode.OUTSIDE_IMAGE: Severity.ERROR,
    IssueCode.OUT_OF_BOUNDS: Severity.WARNING,
    IssueCode.TINY_BOX: Severity.WARNING,
    IssueCode.DUPLICATE_BOX: Severity.WARNING,
}

# One-line meaning of each code, used in the generated report.
DESCRIPTIONS: dict[IssueCode, str] = {
    IssueCode.IMAGE_UNREADABLE: "image file cannot be decoded",
    IssueCode.IMAGE_TRUNCATED: "image decodes only by tolerating missing data",
    IssueCode.MISSING_ANNOTATION: "image has no XML annotation (labelling status unknown)",
    IssueCode.MISSING_IMAGE: "XML annotation has no matching image",
    IssueCode.AMBIGUOUS_IMAGE: "several image files share one name (e.g. .jpg and .png)",
    IssueCode.ANNOTATION_UNPARSEABLE: "XML is malformed or not Pascal VOC",
    IssueCode.SIZE_MISMATCH: "size declared in the XML differs from the real image size",
    IssueCode.SIZE_MISSING: "XML declares no usable image size",
    IssueCode.JPEG_MISSING_EOI: "JPEG does not end with its end marker (Ultralytics rewrites such files)",
    IssueCode.EXIF_ROTATED: "EXIF orientation would rotate the pixels the boxes refer to",
    IssueCode.NON_RGB_MODE: "colour mode is not RGB",
    IssueCode.DUPLICATE_IMAGE: "byte-identical to another image (must stay in one split)",
    IssueCode.FILENAME_FIELD_MISMATCH: "`<filename>` in the XML differs from the file name",
    IssueCode.UNEXPECTED_FILE: "file with an unexpected extension in an images/annotations folder",
    IssueCode.NO_OBJECTS: "annotation contains no object (background image)",
    IssueCode.COUNT_MISMATCH: "number of images differs from the count published in the paper",
    IssueCode.MISSING_LABEL: "object has no `<name>`",
    IssueCode.MISSING_BNDBOX: "object has no `<bndbox>`",
    IssueCode.INVALID_COORDINATES: "box coordinates are missing or not numbers",
    IssueCode.UNKNOWN_LABEL: "label outside the configured classes (excluded from training)",
    IssueCode.DEGENERATE_BOX: "box has zero or negative width or height",
    IssueCode.OUTSIDE_IMAGE: "box lies entirely outside the image",
    IssueCode.OUT_OF_BOUNDS: "box extends beyond the image border (to be clipped)",
    IssueCode.TINY_BOX: "box's shorter side is below the configured threshold",
    IssueCode.DUPLICATE_BOX: "same label and coordinates as another object in the image",
}

_OBJECT_PROBLEMS = {
    "missing_label": IssueCode.MISSING_LABEL,
    "missing_bndbox": IssueCode.MISSING_BNDBOX,
    "invalid_coordinates": IssueCode.INVALID_COORDINATES,
}


class DatasetStructureError(RuntimeError):
    """The dataset folders are missing or do not follow the configured layout."""


# --------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class Issue:
    country: str
    stem: str
    object_index: int | None
    code: IssueCode
    detail: str = ""

    @property
    def severity(self) -> Severity:
        return SEVERITY[self.code]


@dataclass(slots=True)
class ObjectRecord:
    country: str
    stem: str
    index: int
    label: str
    class_id: int | None
    xmin: float | None
    ymin: float | None
    xmax: float | None
    ymax: float | None
    valid: bool = False  # usable for training (after clipping to the image)
    issues: list[IssueCode] = field(default_factory=list)


@dataclass(slots=True)
class ImageRecord:
    country: str
    stem: str
    image_file: str  # relative to raw_dir, "/"-separated; "" if missing
    annotation_file: str
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    format: str | None = None
    exif_orientation: int | None = None
    md5: str | None = None
    dhash: str | None = None
    jpeg_eoi: bool | None = None
    xml_width: int | None = None
    xml_height: int | None = None
    n_objects: int = 0
    n_valid_objects: int = 0
    usable: bool = False  # readable image + parseable annotation
    issues: list[IssueCode] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PairTask:
    """Everything a worker process needs to validate one image/annotation pair."""

    country: str
    stem: str
    image_path: Path | None
    annotation_path: Path | None
    raw_dir: Path
    code_to_id: dict[str, int]
    tiny_box_side_px: float


@dataclass
class ValidationResult:
    countries: tuple[str, ...]
    images: list[ImageRecord]
    objects: list[ObjectRecord]
    issues: list[Issue]
    expected_counts: dict[str, int | None]


# --------------------------------------------------------------------------- object checks
def check_object(
    obj: VocObject,
    width: int | None,
    height: int | None,
    code_to_id: dict[str, int],
    tiny_box_side_px: float,
) -> tuple[bool, list[tuple[IssueCode, str]]]:
    """Validate one object against the real image size. Returns (valid, issues)."""
    issues: list[tuple[IssueCode, str]] = []
    if obj.problem is not None:
        return False, [(_OBJECT_PROBLEMS[obj.problem.value], obj.problem.value)]

    known = obj.label in code_to_id
    if not known:
        issues.append((IssueCode.UNKNOWN_LABEL, obj.label))

    xmin, ymin, xmax, ymax = obj.box
    if xmax <= xmin or ymax <= ymin:
        issues.append((IssueCode.DEGENERATE_BOX, f"({xmin}, {ymin}, {xmax}, {ymax})"))
        return False, issues

    if width is None or height is None:  # no reference size: geometry cannot be checked
        return known, issues

    cx0, cy0 = max(xmin, 0.0), max(ymin, 0.0)
    cx1, cy1 = min(xmax, float(width)), min(ymax, float(height))
    if cx1 <= cx0 or cy1 <= cy0:
        issues.append((IssueCode.OUTSIDE_IMAGE, f"image {width}x{height}"))
        return False, issues
    if (cx0, cy0, cx1, cy1) != (xmin, ymin, xmax, ymax):
        issues.append((IssueCode.OUT_OF_BOUNDS, f"image {width}x{height}"))
    shorter = min(cx1 - cx0, cy1 - cy0)
    if shorter < tiny_box_side_px:
        issues.append((IssueCode.TINY_BOX, f"shorter side {shorter:g}px"))
    return known, issues


# --------------------------------------------------------------------------- one pair
def _relative(path: Path | None, raw_dir: Path) -> str:
    return path.relative_to(raw_dir).as_posix() if path is not None else ""


def _apply_image_info(record: ImageRecord, info: ImageInfo) -> list[tuple[IssueCode, str]]:
    record.width, record.height = info.width, info.height
    record.mode, record.format = info.mode, info.format
    record.exif_orientation, record.md5, record.dhash = info.exif_orientation, info.md5, info.dhash
    record.jpeg_eoi = info.jpeg_eoi
    issues: list[tuple[IssueCode, str]] = []
    if info.truncated:
        issues.append((IssueCode.IMAGE_TRUNCATED, "decodes only with missing data"))
    if info.jpeg_eoi is False:
        issues.append((IssueCode.JPEG_MISSING_EOI, ""))
    if info.rotated_by_exif:
        issues.append((IssueCode.EXIF_ROTATED, f"orientation={info.exif_orientation}"))
    if info.mode != "RGB":
        issues.append((IssueCode.NON_RGB_MODE, info.mode))
    return issues


def validate_pair(task: PairTask) -> tuple[ImageRecord, list[ObjectRecord], list[Issue]]:
    """Validate one image and its annotation. Runs in a worker process."""
    record = ImageRecord(
        country=task.country,
        stem=task.stem,
        image_file=_relative(task.image_path, task.raw_dir),
        annotation_file=_relative(task.annotation_path, task.raw_dir),
    )
    image_issues: list[tuple[IssueCode, str]] = []
    objects: list[ObjectRecord] = []
    object_issues: list[Issue] = []

    image_ok = False
    if task.image_path is None:
        image_issues.append((IssueCode.MISSING_IMAGE, ""))
    else:
        try:
            info = inspect_image(task.image_path)
        except ImageReadError as exc:
            image_issues.append((IssueCode.IMAGE_UNREADABLE, str(exc)))
        else:
            image_issues += _apply_image_info(record, info)
            image_ok = not info.truncated

    annotation: VocAnnotation | None = None
    if task.annotation_path is None:
        image_issues.append((IssueCode.MISSING_ANNOTATION, ""))
    else:
        try:
            annotation = parse_voc(task.annotation_path)
        except VocParseError as exc:
            image_issues.append((IssueCode.ANNOTATION_UNPARSEABLE, str(exc)))

    if annotation is not None:
        record.xml_width, record.xml_height = annotation.width, annotation.height
        record.n_objects = len(annotation.objects)
        if annotation.width is None or annotation.height is None:
            image_issues.append((IssueCode.SIZE_MISSING, ""))
        elif record.width is not None and (annotation.width, annotation.height) != (
            record.width,
            record.height,
        ):
            image_issues.append(
                (
                    IssueCode.SIZE_MISMATCH,
                    f"xml {annotation.width}x{annotation.height}, "
                    f"image {record.width}x{record.height}",
                )
            )
        if task.image_path is not None and annotation.filename not in (
            None,
            task.image_path.name,
        ):
            image_issues.append((IssueCode.FILENAME_FIELD_MISMATCH, str(annotation.filename)))
        if not annotation.objects:
            image_issues.append((IssueCode.NO_OBJECTS, ""))

        # Geometry is checked against the real image; the XML size is a fallback.
        width = record.width if record.width is not None else annotation.width
        height = record.height if record.height is not None else annotation.height
        seen: set[tuple[object, ...]] = set()
        for index, obj in enumerate(annotation.objects):
            valid, found = check_object(obj, width, height, task.code_to_id, task.tiny_box_side_px)
            key = (obj.label, obj.xmin, obj.ymin, obj.xmax, obj.ymax)
            if obj.problem is None and key in seen:
                found.append((IssueCode.DUPLICATE_BOX, ""))
            seen.add(key)
            objects.append(
                ObjectRecord(
                    country=task.country,
                    stem=task.stem,
                    index=index,
                    label=obj.label,
                    class_id=task.code_to_id.get(obj.label),
                    xmin=obj.xmin,
                    ymin=obj.ymin,
                    xmax=obj.xmax,
                    ymax=obj.ymax,
                    valid=valid,
                    issues=[code for code, _ in found],
                )
            )
            object_issues += [
                Issue(task.country, task.stem, index, code, detail) for code, detail in found
            ]

    record.usable = image_ok and annotation is not None
    record.n_valid_objects = sum(o.valid for o in objects)
    record.issues = [code for code, _ in image_issues]
    issues = [Issue(task.country, task.stem, None, code, detail) for code, detail in image_issues]
    return record, objects, issues + object_issues


# --------------------------------------------------------------------------- discovery
def _list_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file())


def _describe(folder: Path) -> str:
    if not folder.exists():
        return "(missing)"
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir())
    return ", ".join(entries[:10]) or "(empty)"


def discover_pairs(
    config: DataConfig, country: str
) -> tuple[list[tuple[str, Path | None, Path | None]], list[Issue]]:
    """Pair images and annotations of one country by file stem."""
    country_dir = Path(config.raw_dir) / country
    images_dir, annotations_dir = config.images_dir(country), config.annotations_dir(country)
    if not country_dir.is_dir():
        raise DatasetStructureError(
            f"{country}: folder {country_dir} not found. Run `roadvision-data download` first."
        )
    for folder in (images_dir, annotations_dir):
        if not folder.is_dir():
            raise DatasetStructureError(
                f"{country}: expected folder {folder} (layout in configs/data.yaml). "
                f"{folder.parent} contains: {_describe(folder.parent)}"
            )

    issues: list[Issue] = []
    images: dict[str, Path] = {}
    for path in _list_files(images_dir):
        if path.suffix.lower() not in config.image_extensions:
            issues.append(Issue(country, path.stem, None, IssueCode.UNEXPECTED_FILE, path.name))
        elif path.stem in images:
            issues.append(Issue(country, path.stem, None, IssueCode.AMBIGUOUS_IMAGE, path.name))
        else:
            images[path.stem] = path

    annotations: dict[str, Path] = {}
    for path in _list_files(annotations_dir):
        if path.suffix.lower() != ".xml":
            issues.append(Issue(country, path.stem, None, IssueCode.UNEXPECTED_FILE, path.name))
        else:
            annotations[path.stem] = path

    stems = sorted(images.keys() | annotations.keys())
    return [(stem, images.get(stem), annotations.get(stem)) for stem in stems], issues


# --------------------------------------------------------------------------- dataset level
def _duplicate_issues(images: Sequence[ImageRecord]) -> list[Issue]:
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in images:
        if record.md5:
            groups[record.md5].append(record)
    issues = []
    for members in groups.values():
        if len(members) < 2:
            continue
        names = [f"{m.country}/{m.stem}" for m in members]
        for member in members:
            others = ", ".join(n for n in names if n != f"{member.country}/{member.stem}")
            member.issues.append(IssueCode.DUPLICATE_IMAGE)
            issues.append(
                Issue(member.country, member.stem, None, IssueCode.DUPLICATE_IMAGE, others)
            )
    return issues


def _count_issues(config: DataConfig, images: Sequence[ImageRecord]) -> list[Issue]:
    found: dict[str, int] = defaultdict(int)
    for record in images:
        if record.image_file:
            found[record.country] += 1
    issues = []
    for country in {r.country for r in images}:
        expected = config.countries.get(country)
        if expected is not None and found[country] != expected:
            issues.append(
                Issue(
                    country,
                    "",
                    None,
                    IssueCode.COUNT_MISMATCH,
                    f"found {found[country]} images, paper reports {expected}",
                )
            )
    return issues


def _run(tasks: list[PairTask], workers: int) -> Iterable[tuple[ImageRecord, list, list]]:
    if workers <= 1 or len(tasks) < 2:
        return map(validate_pair, tasks)
    # "spawn" everywhere: identical behaviour on Windows, Linux and macOS.
    executor = ProcessPoolExecutor(
        max_workers=min(workers, 61), mp_context=multiprocessing.get_context("spawn")
    )
    chunksize = max(1, min(64, len(tasks) // (workers * 8)))

    def results() -> Iterable[tuple[ImageRecord, list, list]]:
        with executor:
            yield from executor.map(validate_pair, tasks, chunksize=chunksize)

    return results()


def validate_dataset(
    config: DataConfig, countries: Sequence[str] | None = None, workers: int = 1
) -> ValidationResult:
    """Validate the selected countries (default: all configured ones)."""
    countries = tuple(countries or config.country_names)
    tasks: list[PairTask] = []
    issues: list[Issue] = []
    for country in countries:
        pairs, discovery_issues = discover_pairs(config, country)
        issues += discovery_issues
        tasks += [
            PairTask(
                country=country,
                stem=stem,
                image_path=image,
                annotation_path=annotation,
                raw_dir=Path(config.raw_dir),
                code_to_id=config.code_to_id,
                tiny_box_side_px=config.validation.tiny_box_side_px,
            )
            for stem, image, annotation in pairs
        ]
        logger.info(f"{country}: {len(pairs)} image/annotation pairs found")
    if not tasks:
        raise DatasetStructureError("no images or annotations found for the selected countries")

    images: list[ImageRecord] = []
    objects: list[ObjectRecord] = []
    step = max(1, len(tasks) // 10)
    for done, (record, record_objects, record_issues) in enumerate(_run(tasks, workers), 1):
        images.append(record)
        objects += record_objects
        issues += record_issues
        if done % step == 0 or done == len(tasks):
            logger.info(f"validated {done}/{len(tasks)} pairs ({100 * done // len(tasks)}%)")

    issues += _duplicate_issues(images)
    issues += _count_issues(config, images)
    issues.sort(
        key=lambda i: (i.country, i.stem, -1 if i.object_index is None else i.object_index, i.code)
    )
    return ValidationResult(
        countries=countries,
        images=images,
        objects=objects,
        issues=issues,
        expected_counts={c: config.countries.get(c) for c in countries},
    )
