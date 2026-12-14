"""Pydantic schemas of the inference API: what /docs (Swagger UI) shows and what every
response is validated against before it leaves the service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    detail: str = Field(description="Why the request was refused, in plain words.")


class Health(BaseModel):
    status: Literal["ok"] = Field(description="The process is up.")
    version: str = Field(description="Version of the roadvision package.")
    model_loaded: bool
    model_error: str | None = Field(description="Why no model is loaded; null when one is.")


class Ready(BaseModel):
    ready: Literal[True]
    sha256: str = Field(description="SHA-256 of the model.onnx being served.")


class Thresholds(BaseModel):
    conf: float = Field(ge=0.0, le=1.0, description="Minimum confidence of a returned box.")
    iou: float = Field(gt=0.0, le=1.0, description="IoU above which NMS merges boxes.")
    max_det: int = Field(ge=1, le=1000, description="At most this many boxes per image.")


class Limits(BaseModel):
    max_upload_mb: float
    max_pixels: int


class ModelInfo(BaseModel):
    file: str = Field(examples=["model.onnx"])
    experiment: str = Field(examples=["colab_E2_yolo11n_dev50_640_continue"])
    sha256: str
    imgsz: int = Field(description="Square input size of the network, in pixels.")
    classes: dict[str, str] = Field(examples=[{"0": "longitudinal_crack", "3": "pothole"}])
    defaults: Thresholds
    limits: Limits
    card: dict[str, Any] | None = Field(
        description="model_card.json written by `roadvision-model export`: lineage "
        "(checkpoint, MLflow run, git commit) and the scores recorded before export."
    )


class Detection(BaseModel):
    box: tuple[float, float, float, float] = Field(
        description="x1, y1, x2, y2 in pixels of the uploaded image (after EXIF rotation).",
        examples=[[48.0, 16.0, 80.0, 48.0]],
    )
    class_id: int
    class_name: str = Field(examples=["pothole"])
    confidence: float = Field(ge=0.0, le=1.0)


class ImageInfo(BaseModel):
    filename: str | None
    width: int
    height: int


class ModelRef(BaseModel):
    experiment: str
    sha256: str


class Timing(BaseModel):
    decode: float = Field(description="Reading and decoding the upload, ms.")
    inference: float = Field(description="Letterbox, ONNX Runtime and NMS, ms.")


class Prediction(BaseModel):
    image: ImageInfo
    detections: list[Detection] = Field(description="Highest confidence first.")
    counts: dict[str, int] = Field(description="Boxes per class, every class listed.")
    thresholds: Thresholds = Field(description="The thresholds actually applied.")
    model: ModelRef
    timing_ms: Timing


ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Empty or unreadable image."},
    413: {"model": ErrorResponse, "description": "Upload too large (bytes or pixels)."},
    503: {"model": ErrorResponse, "description": "No usable model is loaded; says why."},
}
