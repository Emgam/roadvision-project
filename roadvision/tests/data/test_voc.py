from __future__ import annotations

from pathlib import Path

import pytest

from roadvision.data.voc import ObjectProblem, VocParseError, parse_voc

VALID = """<annotation>
  <folder>images</folder>
  <filename>Japan_000001.jpg</filename>
  <size><width>600</width><height>600</height><depth>3</depth></size>
  <object><name> D00 </name><bndbox>
    <xmin>10</xmin><ymin>20.5</ymin><xmax>110</xmax><ymax>220.25</ymax>
  </bndbox></object>
  <object><name>D40</name><bndbox>
    <xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax>
  </bndbox></object>
</annotation>"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "a.xml"
    path.write_text(text, encoding="utf-8")
    return path


def test_parses_size_filename_and_objects(tmp_path: Path) -> None:
    annotation = parse_voc(write(tmp_path, VALID))

    assert annotation.filename == "Japan_000001.jpg"
    assert (annotation.width, annotation.height) == (600, 600)
    assert [o.label for o in annotation.objects] == ["D00", "D40"]  # whitespace stripped
    assert annotation.objects[0].box == (10.0, 20.5, 110.0, 220.25)


def test_float_size_is_accepted_when_integral(tmp_path: Path) -> None:
    text = VALID.replace("<width>600</width>", "<width>600.0</width>")
    assert parse_voc(write(tmp_path, text)).width == 600


@pytest.mark.parametrize("width", ["0", "-5", "abc", "600.5", ""])
def test_unusable_size_becomes_none(tmp_path: Path, width: str) -> None:
    text = VALID.replace("<width>600</width>", f"<width>{width}</width>")
    assert parse_voc(write(tmp_path, text)).width is None


def test_missing_size_element(tmp_path: Path) -> None:
    text = VALID.replace("<size><width>600</width><height>600</height><depth>3</depth></size>", "")
    annotation = parse_voc(write(tmp_path, text))
    assert annotation.width is None and annotation.height is None


def test_no_objects(tmp_path: Path) -> None:
    text = "<annotation><filename>x.jpg</filename></annotation>"
    assert parse_voc(write(tmp_path, text)).objects == ()


@pytest.mark.parametrize(
    ("obj", "problem"),
    [
        ("<object><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>",
         ObjectProblem.MISSING_LABEL),
        ("<object><name>D00</name></object>", ObjectProblem.MISSING_BNDBOX),
        ("<object><name>D00</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax></bndbox></object>",
         ObjectProblem.INVALID_COORDINATES),
        ("<object><name>D00</name><bndbox><xmin>x</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>",
         ObjectProblem.INVALID_COORDINATES),
        ("<object><name>D00</name><bndbox><xmin>nan</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>",
         ObjectProblem.INVALID_COORDINATES),
    ],
    ids=["no-label", "no-bndbox", "missing-coordinate", "non-numeric", "nan"],
)  # fmt: skip
def test_object_problems_are_recorded_not_raised(
    tmp_path: Path, obj: str, problem: ObjectProblem
) -> None:
    annotation = parse_voc(write(tmp_path, f"<annotation>{obj}</annotation>"))
    (parsed,) = annotation.objects
    assert parsed.problem is problem
    with pytest.raises(ValueError, match="no usable box"):
        _ = parsed.box


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("<annotation><size>", "malformed XML"),
        ("", "malformed XML"),
        ("<root><object/></root>", "expected <annotation>"),
    ],
)
def test_malformed_files_raise(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(VocParseError, match=message):
        parse_voc(write(tmp_path, text))


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(VocParseError, match="unreadable"):
        parse_voc(tmp_path / "missing.xml")
