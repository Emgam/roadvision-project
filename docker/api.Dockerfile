# syntax=docker/dockerfile:1
# RoadVision inference API (roadvision-serve): ONNX Runtime + FastAPI, no PyTorch.
#
#   docker build -f docker/api.Dockerfile -t roadvision-api .
#
# The model is not baked in: mount models/onnx at /models and point
# ROADVISION_SERVE_MODEL at a model.onnx (docker-compose.yml does both).
ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"

FROM python:${PYTHON_VERSION}-slim
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    ROADVISION_SERVE_HOST=0.0.0.0 \
    ROADVISION_SERVE_PORT=8000
COPY --from=build /opt/venv /opt/venv
RUN useradd --uid 10001 --home-dir /app --create-home roadvision
USER roadvision
WORKDIR /app
EXPOSE 8000
# /health answers as soon as the process is up, model or not; /ready needs the model.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["roadvision-serve"]
