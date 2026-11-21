# Handoff: owner ⇄ classmate

What goes to the GPU machine, in what order, and what comes back.

## 1. The owner sends

| What | How |
|---|---|
| The code: `roadvision_gpu_training_ready.zip` and `roadvision_gpu_training_ready_SHA256.txt`, or access to the Git repository | Shared Drive folder, or GitHub |
| The data: the zips of `package` and `package_tiles` | `dvc push package package_tiles` to the shared Drive folder (`docs/DATASET_PREPARATION.md`) |
| The E0 reference: `runs/A_yolo11n_baseline/` (`metrics.json`, `roadvision_run.json`, `weights/best.pt`) | A zip in the shared Drive folder |
| Access to the shared Drive folder `roadvision-dvc` | Google Drive sharing |

The code ZIP holds no data, no weights, no credentials and no machine paths. Its
`ARCHIVE_MANIFEST.sha256` lists the SHA-256 of every file in it. Rebuild it from the
repository with:

```powershell
python -m roadvision.utils.handoff
```

The command reads the files Git would commit and leaves out environments, caches, data,
weights, runs, MLflow stores, logs and local configuration. It refuses to write the ZIP if a
file is larger than 5 MB or looks like a credential or a personal path. It then reopens the
ZIP and checks every hash. It writes `dist/roadvision_gpu_training_ready.zip` and
`dist/roadvision_gpu_training_ready_SHA256.txt`.

**Before sending,** the owner commits `dvc.lock` after `dvc repro -s subset protocols tile
package package_tiles`. The `dvc.lock` in the ZIP must contain the two package stages, or
`dvc pull` has nothing to fetch. If the ZIP was built before that, send the updated
`dvc.lock` and `data/subsets/`, `data/splits/` and `reports/tiling/` along with it.

## 2. The classmate does

1. Sections 1–7 of `docs/CLASSMATE_GPU_TRAINING_GUIDE.md`: environment, DVC remote,
   `roadvision-gpu pull --tiles`, `roadvision-gpu check`.
2. Unzip the E0 run folder into `runs/A_yolo11n_baseline/`.
3. Train, in this order:
   - `roadvision-gpu train E1`, then `train E2`, then `train E3`, then `train E4`;
   - optionally `train E5a`, `train E5b` and `train A1`.
4. After each experiment, run `roadvision-gpu evaluate <code>`; run `evaluate E0` once.
5. Run `roadvision-gpu report`, then `roadvision-gpu export`.

## 3. The classmate returns

- `exports/roadvision-export-<date>.zip`, from `roadvision-gpu export`. It contains:
  - every run folder: weights (`best.pt`, `last.pt`), `metrics.json`, `coco_val/metrics.json`,
    `train.log`, image lists, `sampling.json`, plots;
  - a consistent snapshot of her MLflow store;
  - `export_manifest.json`.
- `reports/experiments/README.md` and `summary.json`, from `roadvision-gpu report`.

Everything goes through the shared Drive folder, never Git.

## 4. The owner imports

```powershell
Expand-Archive roadvision-export-<date>.zip -DestinationPath mlflow-classmate
roadvision-train ui --store mlflow-classmate\roadvision-export\mlflow
Copy-Item -Recurse mlflow-classmate\roadvision-export\runs\* runs\
roadvision-train report --out reports/experiments
```

Run IDs are unchanged, so every reported number traces back to its MLflow run. Keep the
classmate's store apart from your own `mlflow/`. A checkpoint moves to `models/checkpoints/`
(DVC-tracked) only once it has been chosen on measured results.
