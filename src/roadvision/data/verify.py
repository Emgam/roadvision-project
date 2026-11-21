"""``roadvision-data verify``: prove that the dataset on this machine is the approved version.

The approved version is what Git and DVC record. ``dvc.lock`` (committed) pins the
packaged zip and its two sidecars (``package`` stage); the ``.json`` sidecar pins the
manifest, the image counts and the per-file checksums; each subset pins its selection.
Checks:

1. the zip's MD5 equals the sidecar's, and both equal ``dvc.lock`` (``--quick`` skips);
2. the manifest's MD5 and split counts equal the approved ones;
3. the manifest is consistent: unique image IDs, no near-duplicate group in two splits,
   every listed image and label file present;
4. every file of the dataset has its recorded MD5, none is missing, none was added
   (``--quick`` skips; Ultralytics' ``*.cache`` label caches are ignored);
5. every development subset belongs to this dataset and its selection file is unmodified.

Training runs checks 2, 3 and 5 before each session (:func:`quick_problems`).
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from roadvision.data.package import (
    SIDECAR_NAME,
    checksums_path,
    file_md5,
    read_checksums,
    sidecar_path,
)
from roadvision.data.protocols import protocol_problems
from roadvision.data.subset import subset_problems
from roadvision.data.tiling import tiles_problems

IGNORED_SUFFIXES = {".cache", ".npy"}  # Ultralytics label caches, regenerated on demand
Status = Literal["ok", "fail", "skip"]


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def lock_outputs(project_root: Path) -> dict[str, str]:
    """``path -> md5`` of every stage output recorded in ``dvc.lock``."""
    lock = project_root / "dvc.lock"
    if not lock.is_file():
        return {}
    stages = (yaml.safe_load(lock.read_text(encoding="utf-8")) or {}).get("stages", {})
    return {
        out["path"]: out.get("md5", "")
        for stage in stages.values()
        for out in stage.get("outs", []) or []
        if "path" in out
    }


def _relative(path: Path, root: Path) -> str | None:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def approved_identity(dataset_root: Path, archive: Path | None) -> tuple[dict[str, Any], str]:
    """The dataset identity written at packaging time, and where it was read from."""
    if archive is not None and sidecar_path(archive).is_file():
        sidecar = json.loads(sidecar_path(archive).read_text(encoding="utf-8"))
        return sidecar.get("dataset", {}), sidecar_path(archive).name
    inner = dataset_root / SIDECAR_NAME
    if inner.is_file():
        return json.loads(inner.read_text(encoding="utf-8")), inner.name
    return {}, ""


def manifest_checks(dataset_root: Path, identity: Mapping[str, Any]) -> list[Check]:
    manifest = dataset_root / "manifest.csv"
    checks = []
    expected = identity.get("manifest_md5")
    actual = file_md5(manifest)
    if expected:
        ok = actual == expected
        checks.append(Check("manifest", "ok" if ok else "fail",
                            f"MD5 {actual}" + ("" if ok else f", approved {expected}")))  # fmt: skip
    else:
        checks.append(Check("manifest", "skip", f"MD5 {actual}; no approved identity to compare"))

    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = Counter(row["split"] for row in rows)
    found = {s: counts.get(s, 0) for s in ("train", "val", "test")}
    approved = identity.get("images")
    if approved:
        ok = found == {s: int(approved.get(s, 0)) for s in found}
        checks.append(Check("split counts", "ok" if ok else "fail",
                            f"{found}" + ("" if ok else f", approved {approved}")))  # fmt: skip
    else:
        checks.append(Check("split counts", "skip", f"{found}"))

    problems = []
    stems = Counter(row["stem"] for row in rows)
    repeated = sorted(s for s, n in stems.items() if n > 1)
    if repeated:
        problems.append(f"{len(repeated)} image IDs listed twice, e.g. {repeated[:3]}")
    splits_of_group: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        splits_of_group[row.get("group") or row["stem"]].add(row["split"])
    spanning = sorted(g for g, s in splits_of_group.items() if len(s) > 1)
    if spanning:
        problems.append(
            f"{len(spanning)} near-duplicate groups span two splits, e.g. {spanning[:3]}"
        )
    missing = [
        path
        for row in rows
        for path in (row["image"], row["label"])
        if not (dataset_root / path).is_file()
    ]
    if missing:
        problems.append(f"{len(missing)} listed files missing, e.g. {missing[:3]}")
    clean = f"{len(rows)} images, no group in two splits, all files present"
    status: Status = "fail" if problems else "ok"
    checks.append(Check("splits and leakage", status, "; ".join(problems) or clean))
    return checks


def archive_checks(
    archive: Path | None, project_root: Path, locked: Mapping[str, str]
) -> list[Check]:
    if archive is None or not archive.is_file():
        return [Check("archive", "skip", f"{archive} not present (not needed once unpacked)")]
    sidecar_file = sidecar_path(archive)
    if not sidecar_file.is_file():
        return [Check("archive", "fail", f"{sidecar_file.name} missing next to {archive.name}")]
    sidecar = json.loads(sidecar_file.read_text(encoding="utf-8"))
    checks = []
    relative = _relative(sidecar_file, project_root)
    if relative is not None and relative in locked:
        ok = file_md5(sidecar_file) == locked[relative]
        checks.append(Check("sidecar vs dvc.lock", "ok" if ok else "fail",
                            "matches" if ok else f"{sidecar_file.name} differs from dvc.lock: "
                            "run `dvc pull package` again"))  # fmt: skip
    actual = file_md5(archive)
    expected = sidecar.get("md5")
    approved = locked.get(_relative(archive, project_root) or "")
    problems = []
    if actual != expected:
        problems.append(f"MD5 {actual}, sidecar {expected}")
    if approved and approved != actual:
        problems.append(f"MD5 {actual}, dvc.lock {approved}")
    checks.append(Check("archive", "fail" if problems else "ok",
                        "; ".join(problems) or f"{archive.name} MD5 {actual}"
                        + (" = dvc.lock" if approved else " (not in dvc.lock)")))  # fmt: skip
    return checks


def file_checks(dataset_root: Path, archive: Path | None) -> list[Check]:
    if archive is None:
        return [Check("files", "skip", "no archive path, so no checksum list")]
    listing = checksums_path(archive)
    if not listing.is_file():
        hint = f"{listing.name} not found (made by `roadvision-data package`)"
        return [Check("files", "skip", hint)]
    sidecar_file = sidecar_path(archive)
    if sidecar_file.is_file():
        recorded = json.loads(sidecar_file.read_text(encoding="utf-8")).get("checksums", {})
        if recorded.get("md5") and recorded["md5"] != file_md5(listing):
            return [Check("files", "fail", f"{listing.name} differs from {sidecar_file.name}")]
    expected = read_checksums(listing)
    present = {
        p.relative_to(dataset_root).as_posix(): p
        for p in dataset_root.rglob("*")
        if p.is_file() and p.suffix not in IGNORED_SUFFIXES
    }
    optional = {SIDECAR_NAME}  # absent in the converted folder, present once restored
    missing = sorted(set(expected) - set(present) - optional)
    unexpected = sorted(set(present) - set(expected))
    changed = sorted(r for r in set(expected) & set(present) if file_md5(present[r]) != expected[r])
    kinds = (("missing", missing), ("modified", changed), ("unexpected", unexpected))
    problems = [f"{len(items)} {label}, e.g. {items[:3]}" for label, items in kinds if items]
    return [Check("files", "fail" if problems else "ok",
                  "; ".join(problems) or f"{len(set(expected) & set(present))} files match their MD5")]  # fmt: skip


def verify_dataset(
    dataset_root: Path,
    project_root: Path,
    *,
    archive: Path | None = None,
    subsets: Mapping[str, Path] | None = None,
    protocols: Mapping[str, Path] | None = None,
    quick: bool = False,
) -> list[Check]:
    required = (dataset_root / "dataset.yaml", dataset_root / "manifest.csv")
    if not all(path.is_file() for path in required):
        return [Check("dataset", "fail", f"{dataset_root} has no dataset.yaml or manifest.csv: run "
                      "`dvc pull package` then `roadvision-data restore --archive ...`")]  # fmt: skip
    identity, source = approved_identity(dataset_root, archive)
    checks = [Check("approved identity", "ok" if identity else "skip",
                    f"from {source}" if identity else "no sidecar found: identity checks skipped")]  # fmt: skip
    if not quick:
        checks += archive_checks(archive, project_root, lock_outputs(project_root))
    checks += manifest_checks(dataset_root, identity)
    if not quick:
        checks += file_checks(dataset_root, archive)
    for name, directory in sorted((subsets or {}).items()):
        if not directory.exists():
            checks.append(Check(f"subset {name}", "skip", "not built yet (`dvc repro subset`)"))
            continue
        problems = subset_problems(directory, dataset_root)
        checks.append(Check(f"subset {name}", "fail" if problems else "ok",
                            "; ".join(problems) or "selection unmodified, built from this dataset"))  # fmt: skip
    for name, directory in sorted((protocols or {}).items()):
        if not directory.exists():
            checks.append(Check(f"protocol {name}", "skip", "not built (`dvc repro protocols`)"))
            continue
        problems = protocol_problems(directory, dataset_root)
        checks.append(Check(f"protocol {name}", "fail" if problems else "ok",
                            "; ".join(problems) or "assignment unmodified, no group in two splits"))  # fmt: skip
    return checks


def verify_tiles(
    tiles_root: Path, dataset_root: Path, project_root: Path, *, archive: Path | None, quick: bool
) -> list[Check]:
    """The tiled dataset: same checks as a dataset, plus "cut from this dataset version"."""
    checks = [
        Check(f"tiles: {c.name}", c.status, c.detail)
        for c in verify_dataset(tiles_root, project_root, archive=archive, quick=quick)
    ]
    if (tiles_root / "manifest.csv").is_file():
        problems = tiles_problems(tiles_root, dataset_root)
        checks.append(Check("tiles: source", "fail" if problems else "ok",
                            "; ".join(problems) or f"cut from {dataset_root.name} (same manifest)"))  # fmt: skip
    return checks


def quick_problems(
    dataset_root: Path, project_root: Path, archive: Path | None, subsets: Mapping[str, Path]
) -> list[str]:
    """Failed checks of the fast verification that training runs before each session."""
    checks = verify_dataset(
        dataset_root, project_root, archive=archive, subsets=subsets, quick=True
    )
    return [f"{c.name}: {c.detail}" for c in checks if c.status == "fail"]


def render(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = [f"[{c.status.upper():^4}] {c.name:<{width}}  {c.detail}" for c in checks]
    failed = sum(c.status == "fail" for c in checks)
    lines.append("")
    verdict = f"dataset NOT VERIFIED: {failed} check(s) failed" if failed else "dataset VERIFIED"
    lines.append(verdict)
    return "\n".join(lines)
