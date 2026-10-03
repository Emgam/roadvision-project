# RoadVision

**End-to-end road damage detection and infrastructure inspection platform.**

RoadVision detects four types of road damage in road images and serves the detector through
an API and an inspection dashboard. The damage types are longitudinal cracks, transverse
cracks, alligator cracks and potholes. It is built as a reproducible system rather than a
notebook:

```
DATA → TRAINING → EXPERIMENT TRACKING → EVALUATION → ONNX EXPORT → FASTAPI → REACT → DOCKER → CI/CD
```

| Layer | Stack |
|---|---|
| Data | RDD2022 (Pascal VOC → YOLO), DVC |
| Training | PyTorch, Ultralytics YOLO11 (n / s / m), Albumentations, MLflow |
| Serving | ONNX, ONNX Runtime, FastAPI, Pydantic v2 |
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Ops | Docker Compose, GitHub Actions, Ruff, Black, pytest |

## Project status

No model has been trained yet. Results will appear here only after they have been
measured, and each will link to its MLflow run.

- [x] **Phase 1**: repository, Python environment, configuration
- [x] **Phase 2**: RDD2022 download, validation and statistics ([report](reports/data/README.md))
- [ ] **Phase 3**: VOC → YOLO conversion, leakage-safe split, annotated samples *(run on the real data; re-run pending for the near-duplicate fix)*
- [ ] **Phase 4**: YOLO11n baseline + MLflow *(training pipeline delivered and tested; no model trained yet)*
- [ ] Phase 5: YOLO11s and controlled experiments (resolution, augmentation)
- [ ] Phase 6: evaluation, error analysis, per-country generalisation
- [ ] Phase 7: ONNX export and PyTorch vs ONNX Runtime benchmark
- [ ] Phase 8: FastAPI inference service + tests
- [ ] Phase 9: React inspection dashboard
- [ ] Phase 10: Docker Compose (frontend, backend, mlflow)
- [ ] Phase 11: GitHub Actions CI/CD
- [ ] Phase 12: documentation and technical report

## Setup

Requirements: **Python 3.11**, Git. An NVIDIA GPU is strongly recommended for training.
Python 3.12 and 3.13 are accepted too, so the package installs on Colab and Kaggle, whose
preinstalled PyTorch matches their own Python; Docker and CI stay on 3.11.

```bash
# 1. Virtual environment
python3.11 -m venv .venv
source .venv/bin/activate              # Windows PowerShell: py -3.11 -m venv .venv ; .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. PyTorch for YOUR hardware first. Get the exact command from https://pytorch.org/get-started/locally/
#    CPU-only example:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. The project (editable) with the ML stack and dev tools
pip install -e ".[ml,dev]"

# 4. Local configuration
cp .env.example .env                   # Windows: copy .env.example .env

# 5. Version control
git init -b main
dvc init
git add .
git commit -m "Phase 1: repository scaffold and configuration"
```

Why install torch separately: plain `pip install torch` gives a CPU-only build on Windows
and a large CUDA build on Linux. The PyTorch index lets you choose the right one.

Dependency groups:

| Group | Install | Contents |
|---|---|---|
| core | `pip install -e .` | pydantic, pydantic-settings, PyYAML, NumPy, Pillow, OpenCV (headless), matplotlib |
| `ml` | `.[ml]` | torch, torchvision, ultralytics, albumentations, mlflow, onnx, onnxruntime, pandas |
| `dev` | `.[dev]` | pytest, pytest-cov, ruff, black (pinned), dvc |

CI only needs `core` and `dev`, so linting and unit tests never download PyTorch.

## Verify the environment

```bash
ruff check . && black --check .    # lint + format
pytest                             # unit tests
roadvision-env                     # environment diagnostic, exit code 0 = ready
roadvision-env --smoke             # + one real YOLO11n inference and an MLflow round-trip
roadvision-env --json > env.json   # machine-readable record of the environment
pytest -m slow                     # + a real 2-epoch YOLO training on CPU (needs the ml group)
```

`--smoke` downloads COCO-pretrained `yolo11n.pt` (about 6 MB) into `models/pretrained/`
and runs it on Ultralytics' sample image. This only proves that PyTorch, Ultralytics and
the weight download work on this machine. It says nothing about road-damage performance.

## Data pipeline

```bash
dvc config cache.type hardlink,symlink    # once: DVC links files instead of copying ~10 GB
dvc repro                                 # download -> validate -> convert (re-runs only what changed)
```

| Stage | Command | Output |
|---|---|---|
| `download` | `roadvision-data download` | `data/raw/RDD2022/<country>/train/` from the official figshare archive (size and MD5 verified) |
| `validate` | `roadvision-data validate` | `data/interim/rdd2022/{images,objects}.csv` + `reports/data/` |
| `convert` | `roadvision-data convert` | `data/processed/rdd2022_yolo/` (Ultralytics dataset) + `reports/dataset/` |

Every command also runs standalone; `download` and `validate` accept `--countries` for
quick trials. Downloads resume after interruptions, and the archive is cached in
`ROADVISION_ARCHIVE_DIR`.

Validation never modifies data. It records every problem (unreadable or truncated images,
missing or malformed annotations, unknown labels, degenerate, out-of-bounds, tiny and
duplicate boxes, size mismatches, duplicate images, count mismatches with the paper) in
`reports/data/issues.csv`. It also writes a Markdown report with statistics and figures
to [`reports/data/README.md`](reports/data/README.md). Outputs are deterministic, so
re-running on the same data produces identical files.

Conversion turns the validated data into an Ultralytics dataset
(`data/processed/rdd2022_yolo/dataset.yaml`) with these rules:
- **Boxes:** VOC boxes are clipped to the image and normalised as continuous pixel edges.
  Objects with other labels (D43, D44, D50, Repair, ...), invalid geometry or duplicates
  are dropped.
- **Images:** EXIF-rotated images are excluded. Images larger than 1280 px (Norway) are
  downscaled once; the labels don't change.
- **Split:** 80/10/10, balanced per country and per class. Consecutive image IDs,
  identical images and near-duplicates always stay in the same split, which is audited
  in the report.
- **Samples:** the sample grids in [`reports/dataset/`](reports/dataset/README.md) are
  drawn from the written YOLO files, which checks the conversion end to end.

## Training

Each experiment is one YAML file in `configs/train/`. It holds every setting that can change
a result: model, dataset, epochs, image size, batch, optimizer, learning rate and
augmentation. The device and the number of dataloader workers are command-line options,
because they do not change what is learned.

| File | Experiment |
|---|---|
| `yolo11n_baseline.yaml` | **A**: YOLO11n, 640 px, 100 epochs (patience 30), SGD lr0 0.01, Ultralytics' default augmentation |
| `smoke.yaml` | 64 train / 32 val images, 1 epoch at 320 px. It proves the pipeline works on a CPU in minutes. Its metrics mean nothing. |

```bash
roadvision-train run --config configs/train/smoke.yaml --device cpu --workers 0   # minutes, on any PC
roadvision-train run --config configs/train/yolo11n_baseline.yaml --device 0       # needs a GPU
roadvision-train ui                                                                # MLflow UI on http://127.0.0.1:5000
```

`run` trains, then evaluates `best.pt` on the validation split. It logs everything to one
MLflow run in the local store `mlflow/` (SQLite database and artifacts):

- **Parameters:** every value of the experiment file, the config file's SHA-256, the dataset identity (DVC hash, manifest MD5, image counts, classes), the git commit, and the Python, PyTorch and Ultralytics versions.
- **Per-epoch metrics:** train losses, learning rates, validation precision, recall, F1, mAP50, mAP50-95, and epoch time.
- **Final metrics (`final/...`):** overall and per-class precision, recall, F1, AP50 and AP50-95; latency (ms/image) and FPS on the training machine; model size, parameters and GFLOPs; training duration; best epoch.
- **Artifacts:** `best.pt`, the experiment file, `results.csv`, the training plots, the confusion matrix and PR curves, and `metrics.json`.

The test split is not used here. It is kept for the final evaluation (Phase 6).

Running the same command again is always safe. The state of the run folder
(`runs/<experiment>/roadvision_run.json`) decides what happens:

| State | `run` does |
|---|---|
| none | starts a new training and a new MLflow run |
| interrupted (Ctrl+C, crash, closed notebook, `--session-hours` pause) | resumes from `weights/last.pt` **into the same MLflow run** |
| trained, not evaluated | evaluates only |
| finished | refuses. `--restart` trains again and keeps the old folder as `<name>.old-<time>`. |

A config file that changed since the run started is refused, so a run never mixes two
configurations. `--session-hours H` stops cleanly after the last epoch that fits in H
hours. The checkpoint stays resumable (exit code 3). This is how training continues
across Kaggle's 12-hour sessions.

### Training on Colab or Kaggle

`notebooks/train_colab.ipynb` runs the same command on a cloud GPU. On your PC:

```bash
roadvision-data package    # data/export/rdd2022_yolo.zip + .json (deterministic, MD5-checked on arrival)
git archive --format=zip --prefix=roadvision/ -o data/export/roadvision-code.zip HEAD
```

Upload the three files to `My Drive/roadvision/` (Colab) or to a private Kaggle dataset,
open the notebook and choose **Run all**; do the same again after a disconnect. On Colab, the run folders
are written to Drive. The MLflow store stays on the VM's local disk and is copied to
Drive after every epoch (`ROADVISION_MLFLOW_MIRROR`). To browse those runs on your PC,
download the Drive folder `mlflow` as `mlflow-colab` and run
`roadvision-train ui --store mlflow-colab`. The paths stored in the database are rewritten
for your machine first.

## Configuration

Configuration is kept out of the source code, in two layers:

1. **Versioned experiment and data definitions** are YAML files in `configs/`. They are
   validated by strict Pydantic models, so unknown keys, inconsistent split ratios and
   non-contiguous class ids are rejected before anything runs.
   - `configs/data.yaml` holds the download source, the dataset paths, the 7 RDD2022
     sub-datasets with their published image counts, the class map, validation
     thresholds and the split.
   - `configs/train/*.yaml` define the training experiments (see [Training](#training)).
2. **Machine and runtime settings** are environment variables, optionally set in `.env`
   (never committed):

| Variable | Default | Purpose |
|---|---|---|
| `ROADVISION_LOG_LEVEL` | `INFO` | `DEBUG` … `CRITICAL` |
| `ROADVISION_LOG_FORMAT` | `console` | `console` or `json` (one JSON object per line) |
| `ROADVISION_DATA_CONFIG` | `configs/data.yaml` | dataset config, relative to the project root |
| `ROADVISION_PROJECT_ROOT` | auto-detected | override root detection |
| `ROADVISION_ARCHIVE_DIR` | `data/archives` | where downloaded archives are cached |
| `ROADVISION_NUM_WORKERS` | `0` (= min(8, CPUs)) | processes used for image validation |
| `ROADVISION_RUNS_DIR` | `runs` | training run folders (weights, plots, `results.csv`) |
| `ROADVISION_MLFLOW_DIR` | `mlflow` | local MLflow store: `mlflow.db` + `artifacts/` |
| `ROADVISION_MLFLOW_MIRROR` | unset | copy of the store kept in sync during training (e.g. Google Drive) |
| `ROADVISION_GIT_COMMIT` | from `git` | code version to log when there is no git checkout (set by the notebook) |
| `MLFLOW_EXPERIMENT_NAME` | `roadvision` | MLflow experiment (standard MLflow variable) |
| `MLFLOW_TRACKING_URI` | unset | only for a remote MLflow server (`http://...`); local runs ignore it |

Real environment variables take precedence over `.env`. Relative paths always resolve
against the project root, not the working directory.

Class map, which is fixed for the lifetime of the project:

| id | code | name |
|---|---|---|
| 0 | D00 | Longitudinal Crack |
| 1 | D10 | Transverse Crack |
| 2 | D20 | Alligator Crack |
| 3 | D40 | Pothole |

## Repository layout

```
roadvision/
├── configs/            # versioned YAML configuration (data.yaml, train/*.yaml)
├── data/               # DVC-managed; see data/README.md (nothing here goes to Git)
├── models/             # DVC-managed weights; see models/README.md
├── notebooks/          # train_colab.ipynb: the training command on Colab / Kaggle GPUs
├── reports/data/       # validation report, statistics and figures (committed)
├── reports/dataset/    # split report and annotated samples (committed)
├── src/roadvision/     # Python package (import roadvision)
│   ├── data/           # download, validation, statistics, VOC→YOLO, split (Phases 2-3)
│   ├── training/       # training + MLflow tracking                        (Phases 4-5)
│   ├── models/         # evaluation, ONNX export, benchmarks               (Phases 6-7)
│   └── utils/          # paths, settings, config, logging, env diagnostic  (Phase 1)
├── tests/              # pytest suite for src/ (synthetic data, no download needed)
├── runs/, mlflow/      # training outputs and the MLflow store (git-ignored)
├── dvc.yaml            # data pipeline
├── pyproject.toml
└── README.md
```

Planned in later phases: `backend/` (FastAPI, Phase 8), `frontend/` (React, Phase 9),
`docker-compose.yml` (Phase 10), `.github/workflows/` (Phase 11) and `rapport/` (Phase 12).
`reports/` holds generated evidence, and `rapport/` will hold the written report that cites it.

The Python package lives in `src/roadvision/` rather than directly in `src/`, so it
imports as `roadvision.*` instead of the ambiguous `src.*`.

## Data and weights policy

- Datasets and model weights are **never** committed to Git. `.gitignore` blocks
  `data/*`, `models/*`, `*.pt`, `*.onnx`, `*.zip`, `runs/`, `mlflow/`, `mlruns/` and
  `.env`, and `tests/test_gitignore.py` enforces this.
- Data is versioned by the DVC pipeline. Raw data is the output of the `download` stage,
  so any machine can rebuild it from the official source, and `dvc.lock` proves the
  result is identical. Selected checkpoints and ONNX models are versioned with DVC.

## Licensing notes

- **RDD2022**: the [figshare record](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
  lists CC BY 4.0, and the organisers' [GitHub README](https://github.com/sekilab/RoadDamageDetector)
  states CC BY-SA 4.0. Attribute the authors, and share any derived data under the same
  terms to satisfy both.
- **Ultralytics YOLO** is AGPL-3.0. Pick a licence for this repository that is compatible
  with it before publishing.

## Acknowledgements

Arya, D. et al., *RDD2022: A multi-national image dataset for automatic road damage
detection*, Geoscience Data Journal, 2024. [arXiv:2209.08538](https://arxiv.org/abs/2209.08538)
