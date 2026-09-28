"""Pascal VOC annotation parsing that reports problems instead of crashing.

A malformed file raises :class:`VocParseError`. Problems inside an otherwise valid file
(an object without a box, non-numeric coordinates, ...) are recorded on the object so the
validator can report them and later stages can drop just that object.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class VocParseError(ValueError):
    """The XML file cannot be read as a Pascal VOC annotation."""


class ObjectProblem(StrEnum):
    MISSING_LABEL = "missing_label"
    MISSING_BNDBOX = "missing_bndbox"
    INVALID_COORDINATES = "invalid_coordinates"


@dataclass(frozen=True, slots=True)
class VocObject:
    label: str
    xmin: float | None
    ymin: float | None
    xmax: float | None
    ymax: float | None
    problem: ObjectProblem | None = None

    @property
    def box(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)``. Only valid when :attr:`problem` is None."""
        if self.problem is not None or None in (self.xmin, self.ymin, self.xmax, self.ymax):
            raise ValueError(f"object has no usable box ({self.problem})")
        return (self.xmin, self.ymin, self.xmax, self.ymax)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class VocAnnotation:
    filename: str | None
    width: int | None
    height: int | None
    objects: tuple[VocObject, ...]


def _text(parent: ET.Element | None, tag: str) -> str | None:
    if parent is None:
        return None
    node = parent.find(tag)
    if node is None or node.text is None:
        return None
    return node.text.strip() or None


def _number(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _dimension(text: str | None) -> int | None:
    value = _number(text)
    if value is None or value <= 0 or not value.is_integer():
        return None
    return int(value)


def _parse_object(node: ET.Element) -> VocObject:
    label = _text(node, "name") or ""
    box = node.find("bndbox")
    if not label:
        return VocObject(label, None, None, None, None, ObjectProblem.MISSING_LABEL)
    if box is None:
        return VocObject(label, None, None, None, None, ObjectProblem.MISSING_BNDBOX)
    coords = [_number(_text(box, tag)) for tag in ("xmin", "ymin", "xmax", "ymax")]
    if any(c is None for c in coords):
        return VocObject(label, None, None, None, None, ObjectProblem.INVALID_COORDINATES)
    xmin, ymin, xmax, ymax = coords
    return VocObject(label, xmin, ymin, xmax, ymax)


def parse_voc(path: Path) -> VocAnnotation:
    """Parse one Pascal VOC XML file."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise VocParseError(f"malformed XML: {exc}") from exc
    except OSError as exc:
        raise VocParseError(f"unreadable file: {exc}") from exc
    if root.tag != "annotation":
        raise VocParseError(f"root element is <{root.tag}>, expected <annotation>")

    size = root.find("size")
    return VocAnnotation(
        filename=_text(root, "filename"),
        width=_dimension(_text(size, "width")),
        height=_dimension(_text(size, "height")),
        objects=tuple(_parse_object(obj) for obj in root.findall("object")),
    )
