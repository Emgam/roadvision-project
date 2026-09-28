"""Project-root discovery, so relative paths behave the same from any working directory."""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

PROJECT_ROOT_ENV = "ROADVISION_PROJECT_ROOT"
_MARKERS = ("pyproject.toml", "configs")


class ProjectRootNotFoundError(RuntimeError):
    """Raised when the RoadVision project root cannot be located."""


def is_project_root(path: Path) -> bool:
    """Return True if `path` looks like the RoadVision repository root."""
    return (path / "pyproject.toml").is_file() and (path / "configs").is_dir()


def _search_upwards(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if is_project_root(candidate):
            return candidate
    return None


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root.

    Resolution order:
    1. the ``ROADVISION_PROJECT_ROOT`` environment variable;
    2. upwards from ``start`` (if given);
    3. upwards from this file (editable install inside the repository);
    4. upwards from the current working directory.
    """
    override = os.environ.get(PROJECT_ROOT_ENV)
    if override:
        root = Path(override).expanduser().resolve()
        if not is_project_root(root):
            raise ProjectRootNotFoundError(
                f"{PROJECT_ROOT_ENV}={override!r} does not contain {' and '.join(_MARKERS)}"
            )
        return root

    starts = [start] if start is not None else []
    starts += [Path(__file__).resolve().parent, Path.cwd()]
    for origin in starts:
        found = _search_upwards(origin.resolve())
        if found is not None:
            return found

    raise ProjectRootNotFoundError(
        "Could not find the RoadVision project root (a folder containing pyproject.toml "
        f"and configs/). Run from inside the repository or set {PROJECT_ROOT_ENV}."
    )


def resolve_path(path: Path, root: Path) -> Path:
    """Return `path` unchanged if absolute, otherwise anchored at `root`."""
    return path if path.is_absolute() else (root / path)


def remove_tree(path: Path) -> None:
    """Delete a folder, including read-only files.

    DVC's hardlink/symlink cache marks tracked files read-only, and on Windows
    :func:`shutil.rmtree` cannot delete read-only files by itself.
    """
    if not path.exists():
        return
    for item in [path, *path.rglob("*")]:
        if not item.is_symlink():
            item.chmod(item.stat().st_mode | stat.S_IWRITE)
    shutil.rmtree(path)
