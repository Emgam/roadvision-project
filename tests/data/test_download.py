"""Download and extraction, against a local HTTP server (no internet needed)."""

from __future__ import annotations

import hashlib
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from roadvision.data import download
from roadvision.data.download import (
    DownloadError,
    ExtractionError,
    download_file,
    extract_country,
    extract_from_bundle,
    find_nested_archive,
    plan_extraction,
    prepare_countries,
    verify_archive,
)
from roadvision.utils.config import DataConfig, SourceConfig

from .http_server import FakeServer
from .synthetic import SyntheticDataset, build_bundle, published_source, zip_country

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB


@pytest.fixture
def server() -> Iterator[FakeServer]:
    with FakeServer() as fake:
        fake.files["/a.zip"] = PAYLOAD
        yield fake


def no_sleep(_: float) -> None:
    pass


# --------------------------------------------------------------------------- download
def test_download_writes_complete_file(server: FakeServer, tmp_path: Path) -> None:
    target = tmp_path / "archives" / "a.zip"
    assert download_file(f"{server.url}/a.zip", target, sleep=no_sleep) is True
    assert target.read_bytes() == PAYLOAD
    assert not target.with_name("a.zip.part").exists()


def test_existing_file_is_not_downloaded_again(server: FakeServer, tmp_path: Path) -> None:
    target = tmp_path / "a.zip"
    target.write_bytes(b"already here")
    assert download_file(f"{server.url}/a.zip", target, sleep=no_sleep) is False
    assert server.requests == []


def test_resumes_from_partial_file(server: FakeServer, tmp_path: Path) -> None:
    target = tmp_path / "a.zip"
    target.with_name("a.zip.part").write_bytes(PAYLOAD[:300_000])

    download_file(f"{server.url}/a.zip", target, sleep=no_sleep)

    assert target.read_bytes() == PAYLOAD
    assert server.requests[0]["Range"] == "bytes=300000-"


def test_dropped_connection_is_resumed(server: FakeServer, tmp_path: Path) -> None:
    server.drop_after = 100_000
    target = tmp_path / "a.zip"

    download_file(f"{server.url}/a.zip", target, sleep=no_sleep)

    assert target.read_bytes() == PAYLOAD
    assert len(server.requests) == 2
    assert server.requests[1]["Range"].startswith("bytes=")


def test_resume_survives_a_redirect_to_a_signed_url(server: FakeServer, tmp_path: Path) -> None:
    """figshare answers with a 302 to a short-lived storage URL: Range must follow it."""
    server.redirects["/files/1"] = f"{server.url}/a.zip"
    target = tmp_path / "a.zip"
    target.with_name("a.zip.part").write_bytes(PAYLOAD[:500_000])

    download_file(f"{server.url}/files/1", target, sleep=no_sleep)

    assert target.read_bytes() == PAYLOAD
    assert [r.get("Range") for r in server.requests] == ["bytes=500000-", "bytes=500000-"]


def test_server_without_range_support_restarts_cleanly(server: FakeServer, tmp_path: Path) -> None:
    server.support_range = False
    target = tmp_path / "a.zip"
    target.with_name("a.zip.part").write_bytes(b"stale partial content")

    download_file(f"{server.url}/a.zip", target, sleep=no_sleep)

    assert target.read_bytes() == PAYLOAD


def test_oversized_partial_file_is_discarded(server: FakeServer, tmp_path: Path) -> None:
    target = tmp_path / "a.zip"
    target.with_name("a.zip.part").write_bytes(PAYLOAD + b"extra")

    download_file(f"{server.url}/a.zip", target, sleep=no_sleep)

    assert target.read_bytes() == PAYLOAD


def test_missing_file_fails_without_retrying(server: FakeServer, tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="HTTP 404"):
        download_file(f"{server.url}/missing.zip", tmp_path / "m.zip", sleep=no_sleep)
    assert len(server.requests) == 1
    assert not (tmp_path / "m.zip").exists()


def test_unreachable_server_fails_after_retries(tmp_path: Path) -> None:
    waits: list[float] = []
    with pytest.raises(DownloadError, match="after 3 attempts"):
        download_file(
            "http://127.0.0.1:9/nothing.zip", tmp_path / "n.zip", attempts=3, sleep=waits.append
        )
    assert waits == [2.0, 4.0]


# --------------------------------------------------------------------------- extraction
def test_plan_extraction_keeps_only_labelled_train_part() -> None:
    names = [
        "Czech/train/images/a.jpg",
        "Czech/train/annotations/xmls/a.xml",
        "Czech/test/images/b.jpg",
        "Czech/train/",
        "__MACOSX/Czech/train/images/._a.jpg",
        "Czech/train/images/.DS_Store",
    ]
    plan = plan_extraction(names, "Czech")
    assert {str(p) for p in plan.values()} == {
        "train/images/a.jpg",
        "train/annotations/xmls/a.xml",
    }


def test_plan_extraction_handles_a_prefix_folder_and_backslashes() -> None:
    plan = plan_extraction(["RDD2022_all\\Czech\\train\\images\\a.jpg"], "Czech")
    assert [str(p) for p in plan.values()] == ["train/images/a.jpg"]


def test_plan_extraction_falls_back_when_country_folder_is_absent() -> None:
    plan = plan_extraction(["train/images/a.jpg", "test/images/b.jpg"], "Czech")
    assert [str(p) for p in plan.values()] == ["train/images/a.jpg"]


def test_plan_extraction_without_fallback_needs_the_country_folder() -> None:
    assert plan_extraction(["train/images/a.jpg"], "Czech", allow_fallback=False) == {}


def test_plan_extraction_rejects_path_traversal() -> None:
    with pytest.raises(ExtractionError, match="unsafe path"):
        plan_extraction(["Czech/train/../../../evil.txt"], "Czech")


def test_extract_country(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    archive = zip_country(synthetic_dataset, "Czech", tmp_path / "Czech.zip", prefix="RDD2022/")
    out = tmp_path / "raw"
    out.mkdir()

    count = extract_country(archive, "Czech", out)

    assert (out / "Czech" / "train" / "images" / "Czech_000001.jpg").is_file()
    assert not (out / "Czech" / "test").exists()  # unlabelled official test set skipped
    assert count == sum(1 for p in (out / "Czech").rglob("*") if p.is_file())
    assert not (out / ".Czech.partial").exists()
    source = Path(synthetic_dataset.config.raw_dir) / "Czech"
    for original in source.rglob("*"):
        if original.is_file():
            copy = out / "Czech" / original.relative_to(source)
            assert copy.read_bytes() == original.read_bytes(), copy


def test_locked_staging_folder_gives_a_clear_error(
    synthetic_dataset: SyntheticDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = zip_country(synthetic_dataset, "Czech", tmp_path / "Czech.zip")
    out = tmp_path / "raw"
    out.mkdir()

    def locked(source: object, target: object) -> None:
        raise PermissionError("[WinError 5] Access is denied")

    monkeypatch.setattr("roadvision.utils.paths.os.rename", locked)
    monkeypatch.setattr("roadvision.utils.paths.time.sleep", lambda _: None)
    with pytest.raises(ExtractionError, match="Another program"):
        extract_country(archive, "Czech", out)
    assert not (out / "Czech").exists()


def test_archive_without_the_country_fails_clearly(tmp_path: Path) -> None:
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("Norway/test/images/a.jpg", b"x")
    with pytest.raises(ExtractionError, match="no 'Czech/train/' entries"):
        extract_country(archive, "Czech", tmp_path)
    assert not (tmp_path / "Czech").exists()


def test_corrupt_archive_leaves_no_partial_folder(tmp_path: Path) -> None:
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("Czech/train/images/a.jpg", b"A" * 5000)
    data = bytearray(archive.read_bytes())
    data[100:110] = b"B" * 10  # flip stored bytes: CRC check must fail
    archive.write_bytes(bytes(data))

    with pytest.raises(ExtractionError, match="corrupt"):
        extract_country(archive, "Czech", tmp_path)
    assert not (tmp_path / "Czech").exists()
    assert not (tmp_path / ".Czech.partial").exists()


# --------------------------------------------------------------------------- verification
def test_verify_archive_accepts_the_published_checksum(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    archive.write_bytes(PAYLOAD)
    digest = hashlib.md5(PAYLOAD, usedforsecurity=False).hexdigest()

    verify_archive(archive, len(PAYLOAD), digest)

    assert (tmp_path / "a.zip.verified").is_file()


def test_verified_archive_is_not_hashed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "a.zip"
    archive.write_bytes(PAYLOAD)
    digest = hashlib.md5(PAYLOAD, usedforsecurity=False).hexdigest()
    verify_archive(archive, len(PAYLOAD), digest)

    def fail(_: Path) -> str:
        raise AssertionError("MD5 recomputed")

    monkeypatch.setattr(download, "file_md5", fail)
    verify_archive(archive, len(PAYLOAD), digest)  # the marker short-circuits


def test_wrong_checksum_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    archive.write_bytes(PAYLOAD)
    with pytest.raises(DownloadError, match="corrupt"):
        verify_archive(archive, len(PAYLOAD), "0" * 32)
    assert not (tmp_path / "a.zip.verified").exists()


def test_wrong_size_is_rejected_before_hashing(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    archive.write_bytes(PAYLOAD[:10])
    with pytest.raises(DownloadError, match="published size"):
        verify_archive(archive, len(PAYLOAD), "0" * 32)


# --------------------------------------------------------------------------- multi-country archive
@pytest.mark.parametrize("nested", [True, False], ids=["nested-zips", "folders"])
def test_extract_from_bundle(
    synthetic_dataset: SyntheticDataset, tmp_path: Path, nested: bool
) -> None:
    bundle = build_bundle(synthetic_dataset, tmp_path / "bundle.zip", nested=nested)
    out = tmp_path / "raw"
    out.mkdir()

    count = extract_from_bundle(bundle, "China_Drone", out, work_dir=tmp_path)

    assert count == 4  # 2 images + 2 annotations, official test/ folder skipped
    assert (out / "China_Drone" / "train" / "images" / "China_Drone_000001.jpg").is_file()
    assert not (out / "Czech").exists()  # only the requested country
    assert not list(tmp_path.glob(".*.inner.zip"))  # temporary nested archive removed


def test_bundle_without_the_country_fails_clearly(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    bundle = build_bundle(synthetic_dataset, tmp_path / "bundle.zip", nested=True)
    with pytest.raises(ExtractionError, match=r"neither 'Japan/train/' nor 'Japan.zip'"):
        extract_from_bundle(bundle, "Japan", tmp_path, work_dir=tmp_path)


def test_find_nested_archive_ignores_junk_and_accepts_prefixed_names(tmp_path: Path) -> None:
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("__MACOSX/data/._Czech.zip", b"x")
        zf.writestr("data/RDD2022_Czech.zip", b"x")
    with zipfile.ZipFile(archive) as zf:
        found = find_nested_archive(zf.infolist(), "czech")
    assert found is not None and found.filename == "data/RDD2022_Czech.zip"


# --------------------------------------------------------------------------- orchestration
def serve_bundle(dataset: SyntheticDataset, tmp_path: Path, fake: FakeServer) -> DataConfig:
    bundle = build_bundle(dataset, tmp_path / "published" / "RDD2022.zip", nested=True)
    fake.files["/files/1"] = bundle.read_bytes()
    source = SourceConfig.model_validate(published_source(bundle, f"{fake.url}/files/1"))
    return dataset.config.model_copy(update={"source": source, "raw_dir": tmp_path / "fresh"})


def test_prepare_countries_end_to_end(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    with FakeServer() as fake:
        config = serve_bundle(synthetic_dataset, tmp_path, fake)
        archives = tmp_path / "archives"

        results = prepare_countries(config, archives, ["Czech", "China_Drone"])
        assert [r.country for r in results] == ["Czech", "China_Drone"]
        assert all(r.downloaded and r.extracted_files for r in results)
        assert (config.raw_dir / "Czech" / "train" / "images" / "Czech_000002.jpg").is_file()
        assert (archives / "RDD2022.zip.verified").is_file()

        again = prepare_countries(config, archives, ["Czech"])  # nothing to do, no request
        assert again[0].extracted_files is None

        forced = prepare_countries(config, archives, ["Czech"], force=True)  # cached archive
        assert forced[0].extracted_files == results[0].extracted_files
        assert len(fake.requests) == 1  # the archive was downloaded exactly once


def test_corrupt_download_is_not_extracted(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    with FakeServer() as fake:
        config = serve_bundle(synthetic_dataset, tmp_path, fake)
        bad = config.source.model_copy(update={"md5": "f" * 32})
        with pytest.raises(DownloadError, match="corrupt"):
            prepare_countries(config.model_copy(update={"source": bad}), tmp_path / "a", ["Czech"])
    assert not (config.raw_dir / "Czech").exists()
