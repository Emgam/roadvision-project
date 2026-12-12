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
roadvision-env --train             # + what GPU training needs: CUDA GPU (FAIL without), VRAM, CPU, RAM, dataset, DVC remote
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
dvc repro                                 # download -> validate -> convert -> subset, protocols, tile, package(s)
```

| Stage | Command | Output |
|---|---|---|
| `download` | `roadvision-data download` | `data/raw/RDD2022/<country>/train/` from the official figshare archive (size and MD5 verified) |
| `validate` | `roadvision-data validate` | `data/interim/rdd2022/{images,objects}.csv` + `reports/data/` |
| `convert` | `roadvision-data convert` | `data/processed/rdd2022_yolo/` (Ultralytics dataset) + `reports/dataset/` |
| `subset` | `roadvision-data subset` | `data/subsets/dev50/`: a 50% development subset of the **training** images (image IDs + balance report, committed to Git) |
| `protocols` | `roadvision-data protocols` | `data/splits/p60_20_20/`: an **experimental** 60/20/20 split from the same leakage groups (own `split_id`; the main split is never changed) |
| `tile` | `roadvision-data tile` | `data/processed/rdd2022_tiles1024/`: 1024 px training tiles of the high-resolution originals, each in its image's split, + `reports/tiling/` |
| `package` | `roadvision-data package` | `data/export/rdd2022_yolo.zip` + `.json` + `.files.md5`: what a training machine gets with `dvc pull package` |
| `package_tiles` | `roadvision-data package --tiles` | the same for the tiled dataset (`dvc pull package_tiles`, for E4) |

`roadvision-data verify` proves the dataset on any machine is the approved version: zip MD5
against `dvc.lock`, manifest and split counts, no near-duplicate group across splits, the
MD5 of every file, the subsets and the protocols (`verify --tiles` does the same for the
tiles, and checks that they were cut from this dataset version). Training repeats its fast
part before every session. `roadvision-data tile-report` previews the box sizes at 640 / 960
px versus tiles from the converted dataset alone. Details:
[`docs/DATASET_PREPARATION.md`](docs/DATASET_PREPARATION.md).

The development subset `dev50` keeps half of each country's training images, stratified by
the rarest class in each image, so rare classes and multi-class images keep their share and
no class disappears. Validation and test are never subsampled. No image is copied or resized:
the subset is a list of IDs, turned into an image list at training time.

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
| `yolo11n_baseline.yaml` | **E0** (experiment id A): YOLO11n, 640 px, full training split, 100 epochs (patience 30), Ultralytics' default augmentation. The untouched reference. |
| `E1_yolo11n_640_rfs.yaml` | **E1**: YOLO11n, 640 px, dev50, repeat factor sampling, augmentation `road_damage_v1` |
| `E2_yolo11s_640_rfs.yaml` | **E2**: as E1 with YOLO11s |
| `E3_yolo11{n,s}_960_rfs.yaml` | **E3**: the winner of E1/E2 at 960 px |
| `E4_yolo11{n,s}_tiles1024_rfs.yaml` | **E4**: the winner on 1024 px tiles of the high-resolution (Norway) images |
| `E5a_*_clspw.yaml`, `E5b_*_unweighted.yaml` | **E5** (optional): loss weighting `cls_pw` instead of RFS, and no balancing |
| `A1_yolo11n_640_default_aug.yaml` | **A1** (optional): E1 with the default augmentation |
| `smoke.yaml` | 64 train / 32 val images, 1 epoch at 320 px. It proves the pipeline works on a CPU in minutes. Its metrics mean nothing. |

E1–E5 change one factor at a time, train on the development subset and validate on the
complete validation split, so they compare with each other
([`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)). Their batch sizes fit a 4 GB GPU without
mixed precision; `--batch N` overrides the batch on a machine with less memory.

```bash
roadvision-train run --config configs/train/smoke.yaml --device cpu --workers 0   # minutes, on any PC
roadvision-gpu train E1 --device 0                                                 # needs a GPU
roadvision-train evaluate --config configs/train/E1_yolo11n_640_rfs.yaml           # whole-image metrics
roadvision-train report --out reports/experiments                                  # E0-E5 table ("Pending" until run)
roadvision-train export                                                            # runs + MLflow store as one zip, to hand back
roadvision-train ui                                                                # MLflow UI on http://127.0.0.1:5000
```

`run` refuses to train on the CPU unless the experiment is a smoke test (or `--allow-cpu`
is given), and refuses a dataset that `verify` would reject.

`run` trains, then evaluates `best.pt` on the validation split. It logs everything to one
MLflow run in the local store `mlflow/` (SQLite database and artifacts):

- **Parameters:** every value of the experiment file, the config file's SHA-256, the dataset identity (DVC hash, manifest MD5, image counts, classes, mode, `split_id`, tiles), the class balancing and its repeat factors, the git commit, and the Python, PyTorch and Ultralytics versions.
- **Per-epoch metrics:** train losses, learning rates, validation precision, recall, F1, mAP50, mAP50-95, epoch time and peak GPU memory.
- **Final metrics (`final/...`):** overall and per-class precision, recall, F1, AP50 and AP50-95; latency (ms/image) and FPS on the training machine; model size, parameters and GFLOPs; training duration; best epoch; peak GPU memory. The stopping reason is a tag.
- **Artifacts:** `best.pt`, the experiment file, `results.csv`, the training plots, the confusion matrix and PR curves, and `metrics.json`.

The test split is not used here. It is kept for the final evaluation.

`roadvision-train evaluate` scores a trained experiment on whole validation images with
the project's COCO-style evaluator (per class, per size bucket, per country, measured
latency). It uses sliced inference over the training windows for tiled experiments, so E4
is compared on the same images as the others.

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

### Training on another computer with a GPU

[`docs/CLASSMATE_GPU_TRAINING_GUIDE.md`](docs/CLASSMATE_GPU_TRAINING_GUIDE.md) takes a fresh
clone to running experiments, with Windows PowerShell and Linux commands. Everything goes
through `roadvision-gpu`:

1. `pip install -e ".[train]" -c constraints/train.txt` (after the CUDA build of PyTorch);
2. `roadvision-gpu check`: Python, CUDA, GPU, DVC remote, dataset;
3. `roadvision-gpu pull --tiles`: `dvc pull` of the packaged datasets from the shared remote (a
   Google Drive folder, set per machine in `.dvc/config.local`, never committed), restore,
   verify;
4. `roadvision-gpu train E1` … `E4`, `roadvision-gpu evaluate E1` …, `roadvision-gpu report`;
5. `roadvision-gpu export` to send the runs and their MLflow store back
   ([`docs/HANDOFF.md`](docs/HANDOFF.md)).

How the data is prepared and shared: [`docs/DATASET_PREPARATION.md`](docs/DATASET_PREPARATION.md).

### Training on Google Colab

[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) runs the project's own commands
on a Colab GPU. It contains no training code. The dataset comes from the existing DVC remote
with `dvc pull`, MLflow records the run, and the final model is versioned with DVC.

**Credentials.** None are needed:

- the repository is public, so it is cloned without a token;
- the DVC remote is the Google Drive folder `roadvision-dvc`, reached through Colab's Drive
  mount, which shows a Google sign-in prompt;
- nothing goes into Colab Secrets.

If the folder was shared with you, open **Shared with me** in drive.google.com, right-click
`roadvision-dvc` and choose **Organize** > **Add shortcut** > **My Drive**. With Editor access
you can also push models to it.

**Using a different Google account in Colab than on your PC.** The dataset stays in the
`roadvision-dvc` folder of the account that Google Drive for desktop uses on your PC.

1. On that account, share the folder with the Colab account as **Editor** (Viewer is enough to
   train, but not to push models).
2. On the Colab account, open **Shared with me** and add the folder to **My Drive** as a shortcut.
   If the Colab account already has its own `roadvision-dvc` folder, rename or delete it first.
3. In the `drive.mount` pop-up, choose the Colab account. If the wrong Drive got mounted, set
   `REMOUNT_DRIVE = True`.

Before `dvc pull`, the notebook checks that the folder holds the files `dvc.lock` asks for. It
names any file that is missing. Without write access, it trains but skips the model push. Run
folders and the MLflow copy are per account (`My Drive/roadvision`): share that folder too, as
a shortcut named `roadvision`, to continue runs started on the other account.

**Before the first run, on your PC.** This is done when
`dvc status -c package package_tiles` prints "in sync":

```bat
dvc push package package_tiles
git push
```

**In Colab:**

1. Open
   `https://colab.research.google.com/github/Emgam/roadvision-project/blob/main/notebooks/train_colab.ipynb`.
2. Choose **Runtime** > **Change runtime type** > **T4 GPU**.
3. Set `CONFIG` in the first code cell; it defaults to E1.
4. Choose **Runtime** > **Run all**, and allow the Drive access.
5. After a disconnect or a `SESSION_HOURS` pause, choose **Run all** again. Training resumes
   from the last epoch in the same MLflow run. It also goes back to the git commit the run
   started on, which the run state file records.

The notebook runs these commands, so the same run can be reproduced in any shell:

```bash
git clone https://github.com/Emgam/roadvision-project.git /content/roadvision && cd /content/roadvision
git checkout <commit>                                   # main, or the run's code.git_commit
pip install -e ".[train]" -c constraints/train.txt      # Colab's CUDA PyTorch is kept
dvc remote add --local --force --default gdrive /content/drive/MyDrive/roadvision-dvc
export ROADVISION_RUNS_DIR=/content/drive/MyDrive/roadvision/runs        # last.pt survives a disconnect
export ROADVISION_MLFLOW_DIR=/content/mlflow                             # SQLite on the local disk
export ROADVISION_MLFLOW_MIRROR=/content/drive/MyDrive/roadvision/mlflow # copied to Drive every epoch
python -m roadvision.gpu pull                           # dvc pull package (+ --tiles for E4), restore, verify
roadvision-env --train
roadvision-train run --config configs/train/E1_yolo11n_640_rfs.yaml --device 0 --workers 2
roadvision-train evaluate --config configs/train/E1_yolo11n_640_rfs.yaml --device 0
roadvision-train checkpoint --config configs/train/E1_yolo11n_640_rfs.yaml
dvc add models/checkpoints/E1_yolo11n_640_rfs
dvc push models/checkpoints/E1_yolo11n_640_rfs.dvc
```

**Where everything ends up:**

| What | Where |
|---|---|
| Run folder: `last.pt`, `best.pt`, `metrics.json`, `coco_val/`, plots, `train.log`, `roadvision_run.json`, `environment.json` | `My Drive/roadvision/runs/<experiment>/` |
| MLflow store: parameters, per-epoch metrics, artifacts including `best.pt` and `last.pt`, whole-image evaluation | `My Drive/roadvision/mlflow/` (a copy, refreshed after every epoch) |
| The model: `best.pt` and `model.json` | the DVC remote, plus the pointer `My Drive/roadvision/dvc-pointers/<experiment>.dvc` |

**Afterwards, on your PC:**

1. Copy the pointer into `models/checkpoints/` and commit it.
2. Run `dvc pull models/checkpoints/<experiment>.dvc` to get the model.
3. To browse the runs in MLflow, download the Drive folder `mlflow` as `mlflow-colab` and run
   `roadvision-train ui --store mlflow-colab`. The paths stored in the database are rewritten
   for your machine first.

**What makes a run reproducible.** Each run records the following in MLflow:

- `code.git_commit` and `code.git_dirty`;
- the dataset's DVC and manifest hashes (`dataset.dvc_md5`, `dataset.manifest_md5`) and its
  `dataset.split_id`;
- every value of the experiment file and the file's SHA-256 (`config.sha256`);
- the seed (`train.seed`);
- the Python, PyTorch, Ultralytics, MLflow and DVC versions;
- the GPU and `env.runtime` (`colab`, `kaggle` or `local`).

The run ID is written to `metrics.json`. `models/checkpoints/<experiment>/model.json` repeats
what is needed for the published model. The notebook changes no training parameter. One
difference is still logged: Colab's T4 trains with mixed precision, while a GTX 16xx trains
without it (`train.amp_effective`).

### Training on Kaggle

Kaggle cannot reach a Google Drive DVC remote. For Kaggle,
[`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) uses zips uploaded as a private
dataset instead. Create them on your PC:

```bash
roadvision-data package    # data/export/rdd2022_yolo.zip + .json (MD5-checked against dvc.lock on arrival)
git archive --format=zip --prefix=roadvision/ -o data/export/roadvision-code.zip HEAD
```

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
├── configs/            # versioned YAML configuration (data.yaml, train/*.yaml: E0-E5, A1, smoke)
├── constraints/        # train.txt: pinned Ultralytics / MLflow versions
├── data/               # DVC-managed; see data/README.md (only ID lists go to Git)
├── docs/               # classmate GPU guide, dataset preparation, experiments, handoff
├── models/             # DVC-managed weights; see models/README.md
├── notebooks/          # train_colab.ipynb (Colab: DVC pull + MLflow), train_kaggle.ipynb
├── reports/data/       # validation report, statistics and figures (committed)
├── reports/dataset/    # split report and annotated samples (committed)
├── reports/tiling/     # tiling report and box-size comparison (committed, `tile` stage)
├── src/roadvision/     # Python package (import roadvision)
│   ├── data/           # download, validation, VOC→YOLO, split, subsets, protocols, tiling
│   ├── training/       # training, sampling, MLflow tracking, whole-image evaluation, report
│   ├── gpu.py          # `roadvision-gpu`: one command for a training machine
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
  result is identical. Training machines get the packaged dataset from the DVC remote
  (`dvc pull package`) instead. A selected model is versioned with DVC
  (`roadvision-train checkpoint`, then `dvc add` / `dvc push`; one pointer per experiment
  in `models/checkpoints/`). Training checkpoints travel with their MLflow run
  (`roadvision-train export`).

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
