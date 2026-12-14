"""HTTP inference service: a RoadVision ONNX export behind FastAPI (Phase 8).

Endpoints
---------
``GET  /health``   the process is up; says whether a model is loaded (always 200)
``GET  /ready``    200 when a model is loaded, 503 with the reason otherwise
``GET  /model``    what is being served: classes, input size, SHA-256 and the model card
``POST /predict``  multipart ``file`` (JPEG, PNG, BMP or WebP) -> detections in image pixels

Boxes are ``[x1, y1, x2, y2]`` in the pixels of the uploaded image after its EXIF
orientation is applied (as OpenCV decodes it and as browsers display it).

Without a usable model the service still starts, so the dashboard can say why: ``/ready``,
``/model`` and ``/predict`` then answer 503 with the reason. Nothing is ever made up.

The endpoints are asynchronous: the event loop only receives uploads and sends answers,
while decoding and ONNX Runtime run in worker threads (ONNX Runtime sessions are
thread-safe), so a slow inference never blocks /health or other uploads. Every response
is a Pydantic model (``roadvision.serve.schemas``), documented at ``/docs``.
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from roadvision import __version__
from roadvision.models.export import CARD_NAME, sha256
from roadvision.models.onnx_detector import OnnxDetector, OnnxModelError, read_image
from roadvision.serve.schemas import (
    ERRORS,
    Health,
    ModelInfo,
    Prediction,
    Ready,
)
from roadvision.serve.settings import ServeSettings
from roadvision.utils.log import get_logger

log = get_logger(__name__)

NO_MODEL = (
    "no model configured: set ROADVISION_SERVE_MODEL to an exported model.onnx "
    "(roadvision-model export --checkpoint models/checkpoints/<experiment>)"
)


@dataclass
class ModelState:
    """The loaded model, or why there is none."""

    detector: OnnxDetector | None = None
    path: Path | None = None
    sha256: str | None = None
    card: dict[str, Any] | None = None
    error: str | None = NO_MODEL
    loaded_at: float = field(default_factory=time.time)

    @property
    def ready(self) -> bool:
        return self.detector is not None


def load_model(settings: ServeSettings) -> ModelState:
    """Load the ONNX export named in the settings and check it against its model card."""
    if settings.model is None:
        return ModelState()
    path = settings.model
    try:
        detector = OnnxDetector.load(path, threads=settings.threads)
    except OnnxModelError as exc:
        return ModelState(path=path, error=str(exc))
    if not detector.names:
        return ModelState(path=path, error=f"{path} has no class names in its metadata")
    digest = sha256(path)
    card: dict[str, Any] | None = None
    card_path = path.with_name(CARD_NAME)
    if card_path.is_file():
        try:
            card = json.loads(card_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return ModelState(path=path, error=f"{card_path} is not readable JSON: {exc}")
        expected = card.get("sha256")
        if expected and expected != digest:
            return ModelState(
                path=path,
                error=f"{path.name} (sha256 {digest[:12]}) is not the model described by "
                f"{CARD_NAME} (sha256 {expected[:12]}): pull or export it again",
            )
        classes = card.get("classes")
        if classes and {int(k): v for k, v in classes.items()} != detector.names:
            return ModelState(path=path, error=f"{CARD_NAME} lists other classes than {path.name}")
    return ModelState(detector=detector, path=path, sha256=digest, card=card, error=None)


def _model_summary(state: ModelState) -> dict[str, Any]:
    assert state.detector is not None and state.path is not None
    experiment = (state.card or {}).get("experiment")
    if isinstance(experiment, dict):  # model cards store {"id": ..., "name": ...}
        experiment = experiment.get("name")
    return {
        "file": state.path.name,
        "experiment": experiment or state.path.parent.name,
        "sha256": state.sha256,
        "imgsz": state.detector.imgsz,
        "classes": {str(k): v for k, v in sorted(state.detector.names.items())},
    }


def _image_size(data: bytes) -> tuple[int, int]:
    """Width and height from the header only, before anything is decoded."""
    try:
        with Image.open(io.BytesIO(data)) as header:
            return header.size
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, f"image has too many pixels: {exc}") from exc
    except (UnidentifiedImageError, OSError, ValueError, ImportError) as exc:
        raise HTTPException(400, "not a readable image (JPEG, PNG, BMP or WebP expected)") from exc


def create_app(
    settings: ServeSettings | None = None,
    *,
    loader: Callable[[ServeSettings], ModelState] = load_model,
) -> FastAPI:
    settings = settings or ServeSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = loader(settings)
        app.state.model = state
        if state.ready:
            log.info("serving %s (sha256 %s)", state.path, (state.sha256 or "")[:12])
        else:
            log.warning("no model loaded: %s", state.error)
        yield

    app = FastAPI(
        title="RoadVision inference API",
        version=__version__,
        description="Road damage detection (longitudinal, transverse and alligator cracks, "
        "potholes) with the ONNX export of a RoadVision YOLO11 model. Upload a photo or a "
        "webcam frame to `/predict`.",
        lifespan=lifespan,
        openapi_tags=[
            {"name": "inference", "description": "Detect damage in an image."},
            {"name": "model", "description": "What is being served."},
            {"name": "service", "description": "Health checks for containers."},
        ],
    )
    app.state.model = ModelState()
    app.state.settings = settings
    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def refuse_large_uploads(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Refuse before the body is read when the client announces its size; the
        # endpoint still checks what actually arrives.
        length = request.headers.get("content-length")
        limit = settings.max_upload_bytes + 64 * 1024  # room for the form fields
        if request.method == "POST" and length and length.isdigit() and int(length) > limit:
            return JSONResponse(
                {"detail": f"upload larger than {settings.max_upload_mb:g} MB"}, status_code=413
            )
        return await call_next(request)

    def ready_model(request: Request) -> ModelState:
        state: ModelState = request.app.state.model
        if not state.ready:
            raise HTTPException(503, state.error or NO_MODEL)
        return state

    @app.get("/health", response_model=Health, tags=["service"])
    async def health(request: Request) -> Health:
        """Always 200 while the process runs; says whether a model is loaded and why not."""
        state: ModelState = request.app.state.model
        return Health(
            status="ok", version=__version__, model_loaded=state.ready, model_error=state.error
        )

    @app.get("/ready", response_model=Ready, responses={503: ERRORS[503]}, tags=["service"])
    async def ready(request: Request) -> Ready:
        """200 when a model is loaded, 503 with the reason otherwise."""
        state = ready_model(request)
        return Ready(ready=True, sha256=state.sha256 or "")

    @app.get("/model", response_model=ModelInfo, responses={503: ERRORS[503]}, tags=["model"])
    async def model(request: Request) -> dict[str, Any]:
        """What is served: classes, input size, SHA-256, default thresholds and model card."""
        state = ready_model(request)
        return {
            **_model_summary(state),
            "defaults": {"conf": settings.conf, "iou": settings.iou, "max_det": settings.max_det},
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_pixels": settings.max_pixels},
            "card": state.card,
        }

    @app.post("/predict", response_model=Prediction, responses=ERRORS, tags=["inference"])
    async def predict(
        request: Request,
        file: Annotated[UploadFile, File(description="JPEG, PNG, BMP or WebP image")],
        conf: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        iou: Annotated[float | None, Query(gt=0.0, le=1.0)] = None,
        max_det: Annotated[int | None, Query(ge=1, le=1000)] = None,
    ) -> dict[str, Any]:
        """Detect road damage in one photo (or one webcam frame).

        Boxes are in the pixels of the uploaded image after its EXIF rotation. Thresholds
        not given fall back to the service defaults (see /model).
        """
        state = ready_model(request)
        detector = state.detector
        assert detector is not None
        started = time.perf_counter()
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"upload larger than {settings.max_upload_mb:g} MB")
        if not data:
            raise HTTPException(400, "empty upload")
        width, height = _image_size(data)
        if width * height > settings.max_pixels:
            raise HTTPException(
                413, f"image is {width}x{height}; at most {settings.max_pixels:,} pixels"
            )
        try:
            image = await run_in_threadpool(read_image, data)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        decoded = time.perf_counter()
        thresholds = {
            "conf": settings.conf if conf is None else conf,
            "iou": settings.iou if iou is None else iou,
            "max_det": settings.max_det if max_det is None else max_det,
        }
        detections = await run_in_threadpool(lambda: detector.predict(image, **thresholds))
        finished = time.perf_counter()
        counts = {name: 0 for _, name in sorted(detector.names.items())}
        for detection in detections:
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        log.info(
            "predicted %d boxes on %s (%dx%d) in %.0f ms",
            len(detections),
            file.filename,
            image.shape[1],
            image.shape[0],
            (finished - decoded) * 1000,
        )
        return {
            "image": {"filename": file.filename, "width": image.shape[1], "height": image.shape[0]},
            "detections": [detection.as_dict() for detection in detections],
            "counts": counts,
            "thresholds": thresholds,
            "model": {
                "experiment": _model_summary(state)["experiment"],
                "sha256": state.sha256,
            },
            "timing_ms": {
                "decode": round((decoded - started) * 1000, 1),
                "inference": round((finished - decoded) * 1000, 1),
            },
        }

    return app
