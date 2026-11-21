"""Logging setup shared by all RoadVision scripts.

Two formats:
- ``console``: readable single lines for interactive use;
- ``json``: one JSON object per line, easy to grep, ship to a log collector or parse in tests.

Structured fields are passed with ``extra``::

    logger.info("split created", extra={"train": 9000, "val": 1100, "seed": 42})
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from roadvision.utils.settings import LogFormat, LogLevel

# Attributes every LogRecord has; anything else was supplied through `extra=`.
_RESERVED = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",
}

_CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_HANDLER_NAME = "roadvision"


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(record).items() if k not in _RESERVED and not k.startswith("_")}


class JsonFormatter(logging.Formatter):
    """Render each record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(_extra_fields(record))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """Human-readable lines; structured fields are appended as ``key=value``."""

    def __init__(self) -> None:
        super().__init__(fmt=_CONSOLE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        extras = _extra_fields(record)
        if extras:
            line += " | " + " ".join(f"{k}={v}" for k, v in extras.items())
        return line


def setup_logging(
    level: LogLevel = "INFO", fmt: LogFormat = "console", stream: TextIO | None = None
) -> None:
    """Configure the root logger. Safe to call repeatedly: the previous handler is replaced."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter() if fmt == "json" else ConsoleFormatter())

    root = logging.getLogger()
    for existing in list(root.handlers):
        if existing.get_name() == _HANDLER_NAME:
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger; call :func:`setup_logging` once at program start."""
    return logging.getLogger(name)


@contextmanager
def log_to_file(path: Path, loggers: tuple[str, ...] = ("", "ultralytics")) -> Iterator[Path]:
    """Also write log records to `path` (appended) while the block runs.

    Used for the training log kept in each run folder and logged to MLflow. Besides the
    root logger it attaches to Ultralytics' own logger, which does not propagate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(ConsoleFormatter())
    targets = [logging.getLogger(name) for name in loggers]
    for target in targets:
        target.addHandler(handler)
    try:
        yield path
    finally:
        for target in targets:
            target.removeHandler(handler)
        handler.close()
