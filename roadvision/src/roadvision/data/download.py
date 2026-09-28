"""Download the official RDD2022 archives and extract their labelled part.

Guarantees:
- downloads resume after an interruption (HTTP Range) and are retried on transient errors;
- an archive only gets its final name once its size matches what the server announced;
- every extracted file is CRC-checked by :mod:`zipfile` while it is written;
- a country folder appears only once it is completely extracted (staging folder + rename);
- zip entries that would escape the target folder are rejected.
"""

from __future__ import annotations

import http.client
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from roadvision.utils.config import DataConfig
from roadvision.utils.log import get_logger
from roadvision.utils.paths import remove_tree

logger = get_logger(__name__)

CHUNK_SIZE = 1 << 20  # 1 MiB
SUBSET = "train"
_JUNK_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}


class DownloadError(RuntimeError):
    """The archive could not be downloaded completely."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class ExtractionError(RuntimeError):
    """The archive is corrupt or does not have the expected layout."""


@dataclass(frozen=True)
class CountryResult:
    country: str
    archive: Path
    downloaded: bool
    extracted_files: int | None  # None when the folder already existed and was kept


# --------------------------------------------------------------------------- download
class _Progress:
    """Log progress every 10 % (or every 100 MiB when the size is unknown)."""

    def __init__(self, label: str, total: int | None, start: int = 0) -> None:
        self.label, self.total, self.done = label, total, start
        self._next_log = self._step()

    def _step(self) -> int:
        if self.total:
            return (self.done * 10 // self.total + 1) * self.total // 10
        return (self.done // (100 * CHUNK_SIZE) + 1) * 100 * CHUNK_SIZE

    def update(self, n: int) -> None:
        self.done += n
        if self.done >= self._next_log:
            if self.total:
                pct = 100 * self.done // self.total
                logger.info(f"{self.label}: {pct}% of {self.total / 1e6:,.0f} MB")
            else:
                logger.info(f"{self.label}: {self.done / 1e6:,.0f} MB")
            self._next_log = self._step()


def _total_size(response: object, offset: int, partial: bool) -> int | None:
    headers = response.headers  # type: ignore[attr-defined]
    if partial:
        match = re.match(r"bytes \d+-\d+/(\d+)", headers.get("Content-Range", ""))
        return int(match.group(1)) if match else None
    length = headers.get("Content-Length")
    return int(length) if length is not None else None


def _download_once(url: str, part: Path, timeout: float) -> tuple[int, int | None]:
    """One attempt: append to `part` from its current size. Returns (bytes on disk, total)."""
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "roadvision-data/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and offset:  # nothing left to fetch, or a stale partial file
            part.unlink()
            raise DownloadError("server rejected the resume offset; restarting") from exc
        # Client errors (404, 403, ...) will not fix themselves; timeouts and 5xx might.
        retryable = exc.code >= 500 or exc.code in (408, 429)
        raise DownloadError(f"HTTP {exc.code} {exc.reason} for {url}", retryable=retryable) from exc

    with response:
        partial = offset > 0 and response.status == 206
        if offset and not partial:
            logger.info("server does not support resuming; restarting from zero")
            offset = 0
        total = _total_size(response, offset, partial)
        progress = _Progress(part.name.removesuffix(".part"), total, start=offset)
        with part.open("ab" if partial else "wb") as handle:
            while chunk := response.read(CHUNK_SIZE):
                handle.write(chunk)
                progress.update(len(chunk))
    return part.stat().st_size, total


def download_file(
    url: str,
    destination: Path,
    *,
    attempts: int = 5,
    timeout: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Download `url` to `destination`, resuming from ``<destination>.part``.

    Returns False if `destination` already exists (nothing downloaded), True otherwise.
    """
    if destination.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            size, total = _download_once(url, part, timeout)
        except DownloadError as exc:
            if not exc.retryable:
                raise
            last_error = exc
        except (http.client.HTTPException, OSError) as exc:  # dropped connection, timeout, ...
            last_error = exc
        else:
            if total is None or size == total:
                part.replace(destination)
                return True
            last_error = DownloadError(f"connection closed at {size} of {total} bytes")
        if attempt < attempts:
            wait = 2.0 * attempt
            logger.warning(
                f"download attempt {attempt}/{attempts} failed ({last_error}); "
                f"resuming in {wait:.0f}s"
            )
            sleep(wait)
    raise DownloadError(
        f"could not download {url} after {attempts} attempts: {last_error}. "
        "Run the command again to resume."
    )


# --------------------------------------------------------------------------- extraction
def _is_junk(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return any(p == "__MACOSX" for p in parts) or (
        bool(parts) and (parts[-1].startswith("._") or parts[-1] in _JUNK_NAMES)
    )


def plan_extraction(names: Iterable[str], country: str) -> dict[str, PurePosixPath]:
    """Map zip entry names to paths relative to the country folder (``train/...``).

    Entries are matched on ``<country>/train/`` wherever that appears in the path. If the
    archive has no country folder at all, entries under ``train/`` are used instead.
    """
    names = [n.replace("\\", "/") for n in names]
    files = [n for n in names if not n.endswith("/") and not _is_junk(n)]
    strict = re.compile(rf"(?:^|/){re.escape(country)}/{SUBSET}/(.+)$", re.IGNORECASE)
    loose = re.compile(rf"(?:^|/){SUBSET}/(.+)$", re.IGNORECASE)

    plan = {n: m.group(1) for n in files if (m := strict.search(n))}
    if not plan:
        plan = {n: m.group(1) for n in files if (m := loose.search(n))}
        if plan:
            logger.warning(f"no '{country}/' folder in the archive; using its '{SUBSET}/' entries")

    safe: dict[str, PurePosixPath] = {}
    for name, relative in plan.items():
        rel = PurePosixPath(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise ExtractionError(f"unsafe path in archive: {name}")
        safe[name] = PurePosixPath(SUBSET) / rel
    return safe


def extract_country(archive: Path, country: str, raw_dir: Path) -> int:
    """Extract the ``train/`` part of `archive` into ``raw_dir/<country>``. Returns file count."""
    target = raw_dir / country
    staging = raw_dir / f".{country}.partial"
    if staging.exists():
        remove_tree(staging)
    staging.mkdir(parents=True)

    try:
        with zipfile.ZipFile(archive) as zf:
            infos = {info.filename.replace("\\", "/"): info for info in zf.infolist()}
            plan = plan_extraction(infos, country)
            if not plan:
                sample = ", ".join(list(infos)[:5])
                raise ExtractionError(
                    f"no '{country}/{SUBSET}/' entries in {archive.name}; first entries: {sample}"
                )
            root = staging.resolve()
            for name, relative in sorted(plan.items(), key=lambda item: str(item[1])):
                destination = staging.joinpath(*relative.parts)
                if root not in destination.resolve().parents:
                    raise ExtractionError(f"unsafe path in archive: {name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(infos[name]) as source, destination.open("wb") as sink:
                    shutil.copyfileobj(source, sink, CHUNK_SIZE)  # CRC checked at EOF
    except zipfile.BadZipFile as exc:
        remove_tree(staging)
        raise ExtractionError(
            f"{archive} is corrupt ({exc}); delete it and download again"
        ) from exc
    except BaseException:
        remove_tree(staging)
        raise

    staging.rename(target)
    return len(plan)


# --------------------------------------------------------------------------- orchestration
def prepare_countries(
    config: DataConfig,
    archive_dir: Path,
    countries: Iterable[str],
    *,
    force: bool = False,
    downloader: Callable[[str, Path], bool] = download_file,
) -> list[CountryResult]:
    """Ensure each country's archive is downloaded and its labelled part extracted."""
    raw_dir = Path(config.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for country in countries:
        archive = archive_dir / config.source.archive_name(country)
        url = config.source.url_for(country)
        logger.info(f"{country}: archive {archive}")
        downloaded = downloader(url, archive)

        target = raw_dir / country
        if target.exists() and not force:
            logger.info(f"{country}: {target} already exists, kept (use --force to re-extract)")
            results.append(CountryResult(country, archive, downloaded, None))
            continue
        if target.exists():
            remove_tree(target)
        count = extract_country(archive, country, raw_dir)
        logger.info(f"{country}: extracted {count} files", extra={"country": country})
        results.append(CountryResult(country, archive, downloaded, count))
    return results
