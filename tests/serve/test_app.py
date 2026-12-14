"""The inference API, with a tiny ONNX model whose output is known in advance."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("onnxruntime")
from fastapi.testclient import TestClient
from PIL import Image

from roadvision.serve import cli
from roadvision.serve.app import create_app
from roadvision.serve.settings import ServeSettings

from ..models.tiny_onnx import write_tiny_model, yolo_output

NAMES = {0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack", 3: "pothole"}


@pytest.fixture
def model(tmp_path: Path) -> Path:
    folder = tmp_path / "onnx" / "colab_E2"
    folder.mkdir(parents=True)
    output = yolo_output(
        [
            (32, 32, 16, 16, [0.0, 0.0, 0.1, 0.9]),  # pothole in the middle of the input
            (10, 40, 4, 4, [0.22, 0.0, 0.0, 0.0]),  # a weak crack, under the default 0.25
        ]
    )
    path = write_tiny_model(folder / "model.onnx", output, size=64, names=NAMES)
    card = {
        "experiment": {"id": "CE2", "name": "colab_E2_yolo11n_dev50_640_continue"},
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "classes": {str(k): v for k, v in NAMES.items()},
        "validation": {"mAP50": 0.4768},
    }
    (folder / "model_card.json").write_text(json.dumps(card))
    return path


def client(**settings: object) -> TestClient:
    return TestClient(create_app(ServeSettings(**settings)))


def png(width: int, height: int) -> bytes:
    ok, data = cv2.imencode(".png", np.full((height, width, 3), 90, dtype=np.uint8))
    assert ok
    return data.tobytes()


def test_without_a_model_it_runs_and_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROADVISION_SERVE_MODEL", raising=False)
    with client() as api:
        health = api.get("/health").json()
        assert health["status"] == "ok" and health["model_loaded"] is False
        assert "ROADVISION_SERVE_MODEL" in health["model_error"]
        assert api.get("/ready").status_code == 503
        assert api.get("/model").status_code == 503
        answer = api.post("/predict", files={"file": ("a.png", png(8, 8), "image/png")})
        assert answer.status_code == 503 and "ROADVISION_SERVE_MODEL" in answer.json()["detail"]


def test_predict_returns_boxes_in_image_pixels(model: Path) -> None:
    with client(model=model) as api:
        assert api.get("/ready").json()["ready"] is True
        info = api.get("/model").json()
        assert info["experiment"] == "colab_E2_yolo11n_dev50_640_continue" and info["imgsz"] == 64
        assert info["classes"]["3"] == "pothole" and info["card"]["validation"]["mAP50"] == 0.4768
        assert info["defaults"] == {"conf": 0.25, "iou": 0.7, "max_det": 300}

        # 128x64 -> scaled by 0.5 and padded 16 px top and bottom inside the 64x64 input
        answer = api.post("/predict", files={"file": ("road.png", png(128, 64), "image/png")})
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert body["image"] == {"filename": "road.png", "width": 128, "height": 64}
        assert body["detections"] == [
            {
                "box": [48.0, 16.0, 80.0, 48.0],
                "class_id": 3,
                "class_name": "pothole",
                "confidence": 0.9,
            }
        ]
        assert body["counts"] == {"longitudinal_crack": 0, "transverse_crack": 0, "alligator_crack": 0, "pothole": 1}  # fmt: skip
        assert body["model"]["sha256"] == info["sha256"]
        assert set(body["timing_ms"]) == {"decode", "inference"}

        low = api.post("/predict?conf=0.2", files={"file": ("r.png", png(128, 64), "image/png")})
        assert [d["class_name"] for d in low.json()["detections"]] == ["pothole", "longitudinal_crack"]  # fmt: skip
        none = api.post("/predict?conf=0.95", files={"file": ("r.png", png(128, 64), "image/png")})
        assert none.json()["detections"] == [] and none.json()["thresholds"]["conf"] == 0.95


def test_phone_photos_are_measured_after_their_exif_rotation(model: Path) -> None:
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # stored landscape, shown rotated 90 degrees: portrait
    Image.new("RGB", (120, 60), (90, 90, 90)).save(buffer, "JPEG", exif=exif)
    with client(model=model) as api:
        body = api.post("/predict", files={"file": ("phone.jpg", buffer.getvalue(), "image/jpeg")}).json()  # fmt: skip
    assert (body["image"]["width"], body["image"]["height"]) == (60, 120)


def test_bad_uploads_are_refused_with_a_reason(model: Path) -> None:
    with client(model=model, max_upload_mb=0.01, max_pixels=10_000) as api:

        def send(data: bytes, query: str = "") -> tuple[int, str]:  # fmt: skip
            answer = api.post(f"/predict{query}", files={"file": ("x.png", data, "image/png")})
            return answer.status_code, str(answer.json()["detail"])

        assert send(b"")[0] == 400
        assert send(b"hello") == (400, "not a readable image (JPEG, PNG, BMP or WebP expected)")
        assert send(png(200, 200)) == (413, "image is 200x200; at most 10,000 pixels")
        assert send(np.random.default_rng(0).bytes(20_000)) == (413, "upload larger than 0.01 MB")
        # announced as larger than the limit: refused before the body is parsed
        assert send(np.random.default_rng(0).bytes(200_000)) == (413, "upload larger than 0.01 MB")
        assert send(png(50, 50), "?conf=2")[0] == 422
        assert send(png(50, 50), "?max_det=0")[0] == 422


def test_a_model_that_does_not_match_its_card_is_not_served(model: Path) -> None:
    card = model.with_name("model_card.json")
    data = json.loads(card.read_text())
    card.write_text(json.dumps({**data, "sha256": "0" * 64}))
    with client(model=model) as api:
        error = api.get("/health").json()["model_error"]
        assert "is not the model described by model_card.json" in error
        assert api.get("/ready").status_code == 503
    card.write_text(json.dumps({**data, "classes": {"0": "crack"}}))
    with client(model=model) as api:
        assert "other classes" in api.get("/health").json()["model_error"]
    with client(model=model.with_name("missing.onnx")) as api:
        assert "no ONNX model at" in api.get("/health").json()["model_error"]


def test_cors_is_off_unless_origins_are_listed(model: Path) -> None:
    origin = {"Origin": "http://localhost:5173"}
    with client(model=model) as api:
        assert "access-control-allow-origin" not in api.get("/health", headers=origin).headers
    with client(model=model, cors_origins="http://localhost:5173, http://example.org") as api:
        headers = api.get("/health", headers=origin).headers
        assert headers["access-control-allow-origin"] == "http://localhost:5173"


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch, model: Path) -> None:
    monkeypatch.setenv("ROADVISION_SERVE_MODEL", str(model))
    monkeypatch.setenv("ROADVISION_SERVE_CONF", "0.4")
    monkeypatch.setenv("ROADVISION_SERVE_MAX_UPLOAD_MB", "2")
    settings = ServeSettings()
    assert settings.model == model and settings.conf == 0.4 and settings.max_upload_bytes == 2 * 1024 * 1024  # fmt: skip


def test_check_command(monkeypatch: pytest.MonkeyPatch, model: Path, capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    monkeypatch.setenv("ROADVISION_SERVE_MODEL", str(model))
    assert cli.main(["--check"]) == 0
    assert json.loads(capsys.readouterr().out)["classes"]["3"] == "pothole"
    monkeypatch.delenv("ROADVISION_SERVE_MODEL")
    assert cli.main(["--check"]) == 2
    monkeypatch.setenv("ROADVISION_SERVE_CONF", "high")
    assert cli.main(["--check"]) == 2
    assert "invalid ROADVISION_SERVE_* setting" in capsys.readouterr().err


def test_swagger_documents_typed_schemas(model: Path) -> None:
    with client(model=model) as api:
        schema = api.get("/openapi.json").json()
    components = schema["components"]["schemas"]
    assert {"Prediction", "Detection", "ModelInfo", "Health", "ErrorResponse"} <= set(components)
    predict = schema["paths"]["/predict"]["post"]
    assert predict["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/Prediction"
    }
    assert {"400", "413", "503"} <= set(predict["responses"])
    assert components["Detection"]["properties"]["box"]["maxItems"] == 4


def test_a_slow_inference_does_not_block_other_requests() -> None:
    """Inference runs in a worker thread: /health answers while a prediction is running."""
    import asyncio
    import time as clock

    import httpx

    from roadvision.serve.app import ModelState

    class SlowDetector:
        def __init__(self) -> None:
            self.names = {0: "pothole"}
            self.imgsz = 64

        def predict(self, image: np.ndarray, **thresholds: object) -> list[object]:
            clock.sleep(0.6)
            return []

    app = create_app(ServeSettings())
    app.state.model = ModelState(
        detector=SlowDetector(),  # type: ignore[arg-type]
        path=Path("onnx/slow/model.onnx"),
        sha256="0" * 64,
        error=None,
    )
    finished: dict[str, float] = {}

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as api:

            async def predict() -> None:
                files = {"file": ("a.png", png(32, 32), "image/png")}
                assert (await api.post("/predict", files=files)).status_code == 200
                finished["predict"] = clock.perf_counter()

            async def health() -> None:
                await asyncio.sleep(0.1)  # the prediction is under way
                assert (await api.get("/health")).status_code == 200
                finished["health"] = clock.perf_counter()

            await asyncio.gather(predict(), health())

    asyncio.run(scenario())
    assert finished["health"] < finished["predict"] - 0.3
