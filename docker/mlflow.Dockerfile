# syntax=docker/dockerfile:1
# MLflow UI over a copy of a RoadVision MLflow store (mlflow.db + artifacts/).
#
#   docker build -f docker/mlflow.Dockerfile -t roadvision-mlflow .
#
# Same MLflow as training (constraints/train.txt): a newer MLflow would migrate the
# SQLite schema and an older one could then no longer open it.
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
COPY constraints ./constraints
RUN pip install . mlflow -c constraints/train.txt && rm -rf /src
COPY docker/mlflow-entrypoint.sh /usr/local/bin/mlflow-entrypoint
# /data is where the entrypoint puts its copy of the store: it must belong to the user
# the server runs as (the store itself is mounted read-only at /store).
RUN chmod 0755 /usr/local/bin/mlflow-entrypoint \
    && useradd --uid 10001 --home-dir /app --create-home roadvision \
    && mkdir -p /data && chown roadvision:roadvision /data
USER roadvision
WORKDIR /app
EXPOSE 5000
ENTRYPOINT ["mlflow-entrypoint"]
