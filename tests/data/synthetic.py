"""A small synthetic RDD-like dataset containing every defect the validator must catch.

Built fresh for each test in a temporary folder: no real data is needed and nothing is
committed. `EXPECTED` documents, per file stem, which issue codes must be reported.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from roadvision.data.validate import IssueCode as C
from roadvision.utils.config import DataConfig, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYOUT = {"images": "train/images", "annotations": "train/annotations/xmls"}


def jpeg_bytes(width: int, height: int, seed: int, mode: str = "RGB", exif: bool = False) -> bytes:
    """A deterministic random-texture JPEG (distinct content per seed)."""
    rng = np.random.default_rng(seed)
    shape = (height, width, 3) if mode == "RGB" else (height, width)
    # Smooth blocks + noise: realistic enough for dHash, distinct across seeds.
    blocks = rng.integers(0, 255, size=(8, 8, 3) if mode == "RGB" else (8, 8), dtype=np.uint8)
    base = np.asarray(
        Image.fromarray(blocks).resize((width, height), Image.Resampling.BILINEAR), dtype=np.int16
    )
    noise = rng.integers(-10, 10, size=shape)
    pixels = np.clip(base + noise, 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    kwargs = {}
    if exif:
        info = Image.Exif()
        info[0x0112] = 6
        kwargs["exif"] = info
    Image.fromarray(pixels, mode=mode).save(buffer, "JPEG", quality=90, **kwargs)
    return buffer.getvalue()


def voc_xml(
    filename: str,
    width: int | None,
    height: int | None,
    objects: list[tuple[str, tuple[object, object, object, object] | None]],
) -> str:
    size = (
        f"<size><width>{width}</width><height>{height}</height><depth>3</depth></size>"
        if width is not None
        else ""
    )
    body = []
    for label, box in objects:
        name = f"<name>{label}</name>" if label else ""
        bnd = (
            "<bndbox>"
            + "".join(
                f"<{t}>{v}</{t}>"
                for t, v in zip(("xmin", "ymin", "xmax", "ymax"), box, strict=True)
            )
            + "</bndbox>"
            if box is not None
            else ""
        )
        body.append(f"<object>{name}<pose>Unspecified</pose>{bnd}</object>")
    return (
        f"<annotation><folder>images</folder><filename>{filename}</filename>{size}"
        f"{''.join(body)}</annotation>"
    )


@dataclass
class SyntheticDataset:
    root: Path
    config: DataConfig
    config_path: Path


# Issue codes that must be reported for each stem (image- and object-level together).
EXPECTED: dict[str, set[C]] = {
    "Czech_000001": {C.DUPLICATE_IMAGE},  # byte-identical to Czech_000010
    "Czech_000002": {C.UNKNOWN_LABEL, C.OUT_OF_BOUNDS, C.TINY_BOX, C.DUPLICATE_BOX},
    "Czech_000003": {C.NO_OBJECTS},
    "Czech_000004": {C.IMAGE_TRUNCATED, C.JPEG_MISSING_EOI},
    "Czech_000005": {C.IMAGE_UNREADABLE},
    "Czech_000006": {C.MISSING_ANNOTATION},
    "Czech_000007": {C.MISSING_IMAGE},
    "Czech_000008": {C.ANNOTATION_UNPARSEABLE},
    "Czech_000009": {
        C.SIZE_MISMATCH,
        C.FILENAME_FIELD_MISMATCH,
        C.DEGENERATE_BOX,
        C.OUTSIDE_IMAGE,
        C.MISSING_BNDBOX,
        C.INVALID_COORDINATES,
        C.MISSING_LABEL,
    },
    "Czech_000010": {C.DUPLICATE_IMAGE},
    "Czech_000011": {C.NON_RGB_MODE, C.EXIF_ROTATED},
    "notes": {C.UNEXPECTED_FILE},
    "China_Drone_000001": set(),
    "China_Drone_000002": set(),
}
USABLE = {
    "Czech_000001",
    "Czech_000002",
    "Czech_000003",
    "Czech_000009",
    "Czech_000010",
    "Czech_000011",
    "China_Drone_000001",
    "China_Drone_000002",
}


def build_dataset(root: Path) -> SyntheticDataset:
    """Write the raw folder tree and a matching config file under `root`."""
    raw = root / "data" / "raw" / "RDD2022"
    files: dict[str, dict[str, bytes | str]] = {"Czech": {}, "China_Drone": {}}
    czech, drone = files["Czech"], files["China_Drone"]

    def add(store: dict, stem: str, image: bytes | None, xml: str | None) -> None:
        if image is not None:
            store[f"images/{stem}.jpg"] = image
        if xml is not None:
            store[f"annotations/{stem}.xml"] = xml

    first = jpeg_bytes(600, 600, seed=1)
    add(czech, "Czech_000001", first, voc_xml("Czech_000001.jpg", 600, 600, [
        ("D00", (100, 50, 140, 400)),
        ("D40", (300, 300, 360, 350)),
    ]))  # fmt: skip
    add(czech, "Czech_000002", jpeg_bytes(600, 600, seed=2), voc_xml("Czech_000002.jpg", 600, 600, [
        ("D10", (10, 200, 500, 240)),
        ("D43", (0, 500, 600, 600)),
        ("D20", (400, 400, 650, 590)),
        ("D00", (50, 50, 52, 300)),
        ("D10", (10, 200, 500, 240)),
    ]))  # fmt: skip
    add(
        czech,
        "Czech_000003",
        jpeg_bytes(600, 600, seed=3),
        voc_xml("Czech_000003.jpg", 600, 600, []),
    )
    add(czech, "Czech_000004", jpeg_bytes(600, 600, seed=4)[:-2], voc_xml("Czech_000004.jpg", 600, 600, [
        ("D00", (1, 1, 30, 300)),
    ]))  # fmt: skip
    add(
        czech,
        "Czech_000005",
        b"definitely not a jpeg",
        voc_xml("Czech_000005.jpg", 600, 600, [("D00", (1, 1, 30, 300))]),
    )
    add(czech, "Czech_000006", jpeg_bytes(600, 600, seed=6), None)
    add(czech, "Czech_000007", None, voc_xml("Czech_000007.jpg", 600, 600, [("D00", (1, 1, 9, 9))]))
    add(czech, "Czech_000008", jpeg_bytes(600, 600, seed=8), "<annotation><size>")
    add(czech, "Czech_000009", jpeg_bytes(600, 600, seed=9), voc_xml("renamed.jpg", 640, 640, [
        ("D00", (100, 100, 100, 200)),
        ("D10", (700, 700, 800, 800)),
        ("D20", None),
        ("D40", ("a", 1, 2, 3)),
        ("", (1, 1, 50, 50)),
        ("D40", (200.5, 210.25, 260.75, 270.0)),
    ]))  # fmt: skip
    add(czech, "Czech_000010", first, voc_xml("Czech_000010.jpg", 600, 600, [
        ("D00", (100, 50, 140, 400)),
    ]))  # fmt: skip
    add(czech, "Czech_000011", jpeg_bytes(600, 600, seed=11, mode="L", exif=True),
        voc_xml("Czech_000011.jpg", 600, 600, [("D20", (0, 0, 600, 600))]))  # fmt: skip
    czech["images/notes.txt"] = "stray file"

    add(drone, "China_Drone_000001", jpeg_bytes(512, 512, seed=21), voc_xml("China_Drone_000001.jpg", 512, 512, [
        ("D00", (10, 10, 16, 200)),
        ("D40", (100, 100, 180, 170)),
    ]))  # fmt: skip
    add(drone, "China_Drone_000002", jpeg_bytes(512, 512, seed=22), voc_xml("China_Drone_000002.jpg", 512, 512, [
        ("D20", (50, 60, 300, 330)),
    ]))  # fmt: skip

    for country, store in files.items():
        for relative, content in store.items():
            kind, name = relative.split("/", 1)
            folder = raw / country / LAYOUT["images" if kind == "images" else "annotations"]
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / name
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content, encoding="utf-8")

    config_data = load_yaml(REPO_ROOT / "configs" / "data.yaml")
    # Czech: 10 image files on disk, while the "paper" says 11 -> count_mismatch expected.
    config_data["countries"] = {"China_Drone": 2, "Czech": 11}
    config_path = root / "configs" / "data.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'synthetic'\n", encoding="utf-8")

    config = DataConfig.model_validate(config_data).with_root(root)
    return SyntheticDataset(root=root, config=config, config_path=config_path)


def zip_country(
    dataset: SyntheticDataset, country: str, destination: Path, prefix: str = ""
) -> Path:
    """Package a country folder the way the official archives do (train + a test folder)."""
    source = Path(dataset.config.raw_dir) / country
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                zf.write(path, f"{prefix}{country}/{path.relative_to(source).as_posix()}")
        zf.writestr(f"{prefix}{country}/test/images/unlabelled.jpg", b"x")
        zf.writestr(f"__MACOSX/{prefix}{country}/._junk", b"x")
    return destination


def build_bundle(dataset: SyntheticDataset, destination: Path, *, nested: bool) -> Path:
    """One archive holding every country, like the published RDD2022 archive.

    nested=True: one ``<country>.zip`` per country inside the archive.
    nested=False: plain ``<country>/train/...`` folders inside the archive.
    """
    work = destination.parent / f".{destination.stem}_parts"
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("RDD2022_all_countries/README.txt", "dataset notes")
        bundle.writestr("__MACOSX/RDD2022_all_countries/._Czech.zip", b"junk")
        for country in dataset.config.countries:
            if nested:
                inner = zip_country(dataset, country, work / f"{country}.zip")
                bundle.write(inner, f"RDD2022_all_countries/{country}.zip")
            else:
                source = Path(dataset.config.raw_dir) / country
                for path in sorted(source.rglob("*")):
                    if path.is_file():
                        relative = path.relative_to(source).as_posix()
                        bundle.write(path, f"RDD2022_all_countries/{country}/{relative}")
    return destination


def published_source(archive: Path, url: str) -> dict[str, object]:
    """The `source` config section for `archive` served at `url`, with its real size/MD5."""
    return {
        "url": url,
        "archive_name": archive.name,
        "size_bytes": archive.stat().st_size,
        "md5": hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest(),
    }
