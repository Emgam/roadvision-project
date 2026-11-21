"""Package the YOLO dataset as one verifiable zip, and restore it elsewhere (Colab, Kaggle).

The zip is deterministic (sorted entries, fixed timestamps, no compression: JPEGs do not
compress), so packaging the same dataset twice gives the same MD5. A sidecar
``<archive>.json`` records that MD5; :func:`restore_dataset` checks it before extracting.
A second file, ``<name>.files.md5`` (``md5sum`` format), lists the MD5 of every file of
the dataset, so ``roadvision-data verify`` can prove an unpacked copy is unmodified.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from roadvision.utils.log import get_logger
from roadvision.utils.paths import remove_tree, rename_with_retry, write_text_lf

logger = get_logger(__name__)

SIDECAR_NAME = "roadvision_dataset.json"  # stored inside the dataset root in the zip
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)
_SKIPPED_SUFFIXES = {".cache", ".npy"}  # Ultralytics caches, regenerated on demand
CHUNK = 8 << 20


class PackageError(RuntimeError):
    """The archive is missing, corrupt or not a RoadVision dataset."""


@dataclass(frozen=True)
class PackageInfo:
    archive: Path
    size_bytes: int
    md5: str
    files: int


def file_md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(archive: Path) -> Path:
    return archive.with_name(archive.name + ".json")


def checksums_path(archive: Path) -> Path:
    """``data/export/rdd2022_yolo.zip`` -> ``data/export/rdd2022_yolo.files.md5``."""
    return archive.with_name(f"{archive.stem}.files.md5")


def read_checksums(path: Path) -> dict[str, str]:
    """``relative path -> md5`` from an ``md5sum``-style file."""
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            md5, relative = line.split("  ", 1)
            entries[relative] = md5
    return entries


def package_dataset(dataset_root: Path, archive: Path, identity: dict[str, Any]) -> PackageInfo:
    """Zip `dataset_root` (as ``<root name>/...``) and write ``<archive>.json``."""
    if not (dataset_root / "dataset.yaml").is_file():
        raise PackageError(f"{dataset_root} is not a dataset (no dataset.yaml)")
    files = sorted(
        p
        for p in dataset_root.rglob("*")
        if p.is_file() and p.suffix not in _SKIPPED_SUFFIXES and p.name != SIDECAR_NAME
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + ".part")
    prefix = dataset_root.name
    identity_bytes = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode("utf-8")
    checksums = {SIDECAR_NAME: hashlib.md5(identity_bytes, usedforsecurity=False).hexdigest()}
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        sidecar = zipfile.ZipInfo(f"{prefix}/{SIDECAR_NAME}", _FIXED_TIME)
        zf.writestr(sidecar, identity_bytes)
        for done, path in enumerate(files, 1):
            relative = path.relative_to(dataset_root).as_posix()
            info = zipfile.ZipInfo(f"{prefix}/{relative}", _FIXED_TIME)
            info.compress_type = zipfile.ZIP_STORED
            digest = hashlib.md5(usedforsecurity=False)
            with path.open("rb") as source, zf.open(info, "w", force_zip64=True) as sink:
                while chunk := source.read(CHUNK):
                    digest.update(chunk)
                    sink.write(chunk)
            checksums[relative] = digest.hexdigest()
            if done % 5000 == 0 or done == len(files):
                logger.info(f"packaged {done}/{len(files)} files")
    partial.replace(archive)
    checksum_file = checksums_path(archive)
    write_text_lf(checksum_file, "".join(f"{checksums[k]}  {k}\n" for k in sorted(checksums)))

    result = PackageInfo(archive, archive.stat().st_size, file_md5(archive), len(files) + 1)
    write_text_lf(
        sidecar_path(archive),
        json.dumps(
            {
                "archive": archive.name,
                "size_bytes": result.size_bytes,
                "md5": result.md5,
                "dataset": identity,
                "checksums": {
                    "file": checksum_file.name,
                    "md5": file_md5(checksum_file),
                    "files": len(checksums),
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    return result


def restore_dataset(archive: Path, destination: Path, expected_md5: str | None = None) -> Path:
    """Verify `archive` and extract it into `destination`; returns the dataset root.

    The expected MD5 comes from `expected_md5` or, by default, from ``<archive>.json``.
    An existing dataset with the same name in `destination` is replaced.
    """
    if not archive.is_file():
        raise PackageError(f"archive not found: {archive}")
    if expected_md5 is None and sidecar_path(archive).is_file():
        expected_md5 = json.loads(sidecar_path(archive).read_text(encoding="utf-8"))["md5"]
    if expected_md5 is None:
        logger.warning(f"no {sidecar_path(archive).name} next to the archive: MD5 not checked")
    else:
        logger.info(f"verifying the MD5 of {archive.name}")
        actual = file_md5(archive)
        if actual != expected_md5:
            raise PackageError(
                f"{archive.name} is corrupt or incomplete: MD5 {actual}, expected {expected_md5}. "
                "Copy it again."
            )

    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        roots = {PurePosixPath(n).parts[0] for n in names if PurePosixPath(n).parts}
        if len(roots) != 1 or not any(n.endswith("/dataset.yaml") for n in names):
            raise PackageError(f"{archive.name} is not a RoadVision dataset archive")
        (root_name,) = roots
        for name in names:
            parts = PurePosixPath(name).parts
            if PurePosixPath(name).is_absolute() or ".." in parts:
                raise PackageError(f"unsafe path in archive: {name}")
        destination.mkdir(parents=True, exist_ok=True)
        staging = destination / f".{root_name}.partial"
        remove_tree(staging)
        staging.mkdir()
        try:
            zf.extractall(staging)
        except BaseException:
            remove_tree(staging)
            raise

    target = destination / root_name
    remove_tree(target)
    rename_with_retry(staging / root_name, target)
    remove_tree(staging)
    logger.info(f"restored {len(names)} files to {target}")
    return target
