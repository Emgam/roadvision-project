"""Settings of the inference service, read from ``ROADVISION_SERVE_*`` environment variables.

The service does not need a project checkout (no ``pyproject.toml`` or ``configs/``): in a
container it only has the ONNX export and its model card.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from roadvision.utils.settings import LogFormat, LogLevel


class ServeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ROADVISION_SERVE_", extra="ignore", frozen=True, protected_namespaces=()
    )

    # models/onnx/<experiment>/model.onnx, as written by `roadvision-model export`. The
    # model_card.json beside it is read too. Unset: the service runs and answers 503.
    model: Path | None = None
    threads: int = Field(default=0, ge=0, description="ONNX Runtime threads; 0 = automatic")

    # Defaults for /predict; each request can override them.
    conf: float = Field(default=0.25, ge=0.0, le=1.0)
    iou: float = Field(default=0.7, gt=0.0, le=1.0)
    max_det: int = Field(default=300, ge=1, le=1000)

    # Upload limits: compressed size and decoded pixels (a 12 MP phone photo is fine).
    max_upload_mb: float = Field(default=10.0, gt=0)
    max_pixels: int = Field(default=40_000_000, gt=0)

    # Comma-separated origins allowed to call the API from a browser, e.g. the Vite dev
    # server "http://localhost:5173". Empty: no CORS headers (same-origin through a proxy).
    cors_origins: str = ""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: LogLevel = "INFO"
    log_format: LogFormat = "console"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
