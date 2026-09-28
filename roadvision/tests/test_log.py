from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator

import pytest

from roadvision.utils.log import get_logger, setup_logging


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def test_json_format_emits_one_parseable_object_per_line() -> None:
    stream = io.StringIO()
    setup_logging("INFO", "json", stream=stream)

    get_logger("roadvision.test").info("split created", extra={"train": 9000, "seed": 42})

    record = json.loads(stream.getvalue().strip())
    assert record["level"] == "INFO"
    assert record["logger"] == "roadvision.test"
    assert record["message"] == "split created"
    assert record["train"] == 9000
    assert record["seed"] == 42
    assert record["timestamp"].endswith("+00:00")


def test_json_format_includes_exceptions() -> None:
    stream = io.StringIO()
    setup_logging("INFO", "json", stream=stream)

    try:
        raise ValueError("boom")
    except ValueError:
        get_logger("roadvision.test").exception("failed")

    record = json.loads(stream.getvalue().strip())
    assert record["level"] == "ERROR"
    assert "ValueError: boom" in record["exception"]


def test_console_format_appends_structured_fields() -> None:
    stream = io.StringIO()
    setup_logging("INFO", "console", stream=stream)

    get_logger("roadvision.test").info("converted", extra={"images": 12})

    line = stream.getvalue().strip()
    assert "| INFO     | roadvision.test | converted" in line
    assert line.endswith("images=12")


def test_level_filters_messages() -> None:
    stream = io.StringIO()
    setup_logging("WARNING", "console", stream=stream)

    get_logger("roadvision.test").info("hidden")
    get_logger("roadvision.test").warning("shown")

    output = stream.getvalue()
    assert "hidden" not in output
    assert "shown" in output


def test_setup_is_idempotent() -> None:
    setup_logging("INFO", "console", stream=io.StringIO())
    setup_logging("DEBUG", "json", stream=io.StringIO())

    ours = [h for h in logging.getLogger().handlers if h.get_name() == "roadvision"]
    assert len(ours) == 1
    assert logging.getLogger().level == logging.DEBUG
