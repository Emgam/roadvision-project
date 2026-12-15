#!/bin/sh
# Serve a COPY of the store mounted read-only at /store, so the container never writes
# to your files. The copy's artifact paths are pointed at /data/mlflow (as
# `roadvision-train ui` does on your PC), then the MLflow UI starts on port 5000.
set -eu
if [ ! -f /store/mlflow.db ]; then
    echo "No MLflow store at /store (mlflow.db missing)." >&2
    echo "Set ROADVISION_MLFLOW_STORE to your store folder, e.g. ./mlflow or ./mlflow-final." >&2
    exit 2
fi
rm -rf /data/mlflow
mkdir -p /data/mlflow
cp -R /store/. /data/mlflow/
python -c "from pathlib import Path; from roadvision.training.tracking import localize_store; localize_store(Path('/data/mlflow'))"
# Say which runs and registered models this store holds, so `docker compose logs mlflow`
# shows at once whether ROADVISION_MLFLOW_STORE names the right store.
python - <<'PY'
import sqlite3
db = sqlite3.connect("/data/mlflow/mlflow.db")
q = lambda sql: db.execute(sql).fetchall()
runs = q("SELECT e.name, r.name, r.status FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id"
         " WHERE r.lifecycle_stage = 'active' ORDER BY r.start_time")
print(f"MLflow store: {len(runs)} run(s)")
for experiment, run, status in runs:
    print(f"  {experiment} / {run} ({status})")
try:
    for name, alias, version in q("SELECT name, alias, version FROM registered_model_aliases"):
        print(f"  model {name} @{alias} -> version {version}")
except sqlite3.Error:
    pass
PY
exec mlflow server \
    --backend-store-uri sqlite:////data/mlflow/mlflow.db \
    --artifacts-destination /data/mlflow/artifacts \
    --host 0.0.0.0 --port 5000 \
    "$@"
