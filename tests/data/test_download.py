"""Download and extraction, against a local HTTP server (no internet needed)."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from roadvision.data.download import (
    DownloadError,
    ExtractionError,
    download_file,
    extract_country,
    plan_extraction,
    prepare_countries,
)

from .http_server import FakeServer
from .synthetic import SyntheticDataset, zip_country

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


# --------------------------------------------------------------------------- orchestration
def test_prepare_countries_end_to_end(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    config = synthetic_dataset.config
    with FakeServer() as fake:
        for country in config.countries:
            zipped = zip_country(synthetic_dataset, country, tmp_path / f"{country}.zip")
            fake.files[f"/{config.source.archive_name(country)}"] = zipped.read_bytes()
        config = config.model_copy(
            update={
                "source": config.source.model_copy(update={"base_url": fake.url}),
                "raw_dir": tmp_path / "fresh_raw",
            }
        )
        archives = tmp_path / "archives"
        results = prepare_countries(config, archives, ["Czech"])
        assert results[0].downloaded and results[0].extracted_files
        assert (config.raw_dir / "Czech" / "train" / "images" / "Czech_000002.jpg").is_file()

        again = prepare_countries(config, archives, ["Czech"])  # cached archive, folder kept
        assert not again[0].downloaded and again[0].extracted_files is None

        forced = prepare_countries(config, archives, ["Czech"], force=True)
        assert forced[0].extracted_files == results[0].extracted_files
        assert len(fake.requests) == 1  # the archive was downloaded exactly once
