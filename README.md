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
| Frontend | React 19, TypeScript, Vite, plain CSS, Vitest |
| Ops | Docker Compose, GitHub Actions, Ruff, Black, pytest |

## Project status

Measured so far, on the validation split (3,840 images). The test split is kept for the
final evaluation and has not been scored yet.

| Run | What it is | val mAP50 | val mAP50-95 | Whole-image mAP50 | MLflow run |
|---|---|---|---|---|---|
| `colab_E1_yolo11n_dev50_640` | YOLO11n, 640 px, dev50 subset (Colab T4) | 0.4715 | 0.2113 | 0.4574 | `e6aae9f163524c679be09e01d3947434` |
| `colab_E2_yolo11n_dev50_640_continue` | continuation run, 20 epochs, best epoch 16 (Colab T4) | 0.4768 | 0.2144 | 0.4588 | `e8d5a9534a8e404994f0ae4da0704b27` |

"val" is Ultralytics' validation. "Whole-image" is `roadvision-train evaluate` (the
project's COCO-style evaluator on whole validation images). E2's weights are versioned with
DVC (`models/checkpoints/colab_E2_yolo11n_dev50_640_continue.dvc`).

E2's ONNX export (`models/onnx/colab_E2_yolo11n_dev50_640_continue.dvc`) scores 0.4588
whole-image mAP50 and 0.2006 mAP50-95 on the validation split. On a laptop CPU (Intel Core
i5-10210U, 200 validation photos) it runs in a median 100 ms per photo against 166 ms for
PyTorch and reproduces 242 of PyTorch's 243 boxes
([benchmark](reports/benchmark/colab_E2_yolo11n_dev50_640_continue.md)).

- [x] **Phase 1**: repository, Python environment, configuration
- [x] **Phase 2**: RDD2022 download, validation and statistics ([report](reports/data/README.md))
- [x] **Phase 3**: VOC → YOLO conversion, leakage-safe split (30,703 / 3,840 / 3,840 images), dev50 subset, tiles
- [x] **Phase 4**: YOLO11n training with MLflow tracking and DVC-versioned checkpoints (E1, E2 above)
- [ ] Phase 5: YOLO11s and controlled experiments *(E3 notebooks ready; not run, the GPU quota ran out)*
- [ ] Phase 6: evaluation *(validation and per-country done; test split pending)*
- [x] **Phase 7**: ONNX export, PyTorch vs ONNX Runtime benchmark, MLflow Model Registry (`roadvision-detector@champion`)
- [x] **Phase 8**: asynchronous FastAPI inference service with Pydantic schemas + tests
- [x] **Phase 9**: React inspection dashboard (photo upload and live webcam) + tests
- [ ] **Phase 10**: Docker Compose: API, dashboard, MLflow UI *(compose file validated; images not built yet)*
- [ ] **Phase 11**: GitHub Actions CI/CD: tests, image builds, publication to ghcr.io *(first run on GitHub pending)*
- [ ] Phase 12: technical report *(draft written; test-split numbers pending)*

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

### Training on Google Colab (time-boxed: a first evaluated model in one session)

[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) runs the project's own commands
on a Colab T4. It contains no training code and preprocesses nothing: the dataset version of
`dvc.lock` comes from the existing DVC remote, training uses the committed `dev50` subset,
MLflow records the run, and the final model is versioned with DVC.

| Step | Config (`configs/train/`) | What | When |
|---|---|---|---|
| E1 | `colab_E1_yolo11n_dev50_640.yaml` | YOLO11n, dev50, 640 px, 30 epochs, patience 10, batch 16, AMP | first |
| E2 | `colab_E2_yolo11n_dev50_640_continue.yaml` | E1 continued 20 more epochs (50 in total) from E1's DVC-versioned `best.pt` | only if the notebook says E1 was still improving |
| E3 | `colab_E3_yolo11n_dev50_tiles1024.yaml` | E1 on the existing 1024 px tiles at 1024 px | optional |

All three keep the E1 recipe (repeat factor sampling, `road_damage_v1` augmentation) and
validate on the complete validation split. Nothing starts E2 or E3 automatically.

**Time.** Nothing is promised in advance; it is measured. After every epoch the run logs its
duration and the remaining time at that pace (`time/epoch_s`, `time/eta_h`), and after 3
epochs it states the estimate once. Two limits, both optional:

- `--session-hours H` (`SESSION_HOURS`): pause after the last epoch that fits; **Run all**
  resumes it from `last.pt`, in the same MLflow run;
- `--max-hours H` (`MAX_TRAIN_HOURS`): a total over all sessions; when the next epoch would
  exceed it, training ends for good, as early stopping does, and `best.pt` is still
  evaluated (`stopping_reason = time_budget`).

**GPU memory.** Batch 16 with mixed precision is the starting point on a T4. On CUDA out of
memory, `roadvision-train run` exits with code 4 and the notebook runs it again with half
the batch (down to `MIN_BATCH`). It resumes from the last finished epoch, and the batch actually
used is logged (`train.batch_effective`).

**Loading speed.** The images are read from the Colab machine's own disk, never from Drive,
with 2 dataloader workers (2 CPU cores). `CACHE = "disk"` (`--cache disk`) makes Ultralytics
decode every image once into a `.npy` file beside it, about 20 GB for dev50 and validation.
The notebook leaves it off until an epoch time shows it is worth it. The RAM cache is not
offered: dev50 at 640 px needs more memory than a Colab machine has.

**The `dev50` subset**, recounted from the label files by
`roadvision-data inspect --subset dev50` (the notebook runs it and saves the numbers on
Drive):

| dev50 training images | Value |
|---|---|
| images | 15,361 of 30,703 (validation: all 3,840) |
| bounding boxes | 22,123: longitudinal 10,540, transverse 4,706, alligator 4,266, pothole 2,611 |
| images per country | Japan 4,203, Norway 3,266, India 3,083, United States 1,922, Czech 1,133, China Drone 961, China MotorBike 793 |
| background-only images | 5,881 (38.3%, as in the full training split) |
| fewest instances of one class in one country | 30 (transverse cracks, India) |
| annotation check when it was built | 30,703 label files, 44,001 boxes, 0 problems |
| size on disk | measured by `inspect` on the machine (images + labels, train and validation) |

With repeat factor sampling, an epoch lists 16,702 images, 8.7% more than dev50. The extra
lines repeat images that contain potholes and the rarer cracks.

**MLflow, one writer at a time.** The store lives on the machine's disk, with a copy on Drive
refreshed after every epoch. That copy is protected against two sessions:

- a lease (`session.lock`, refreshed every minute): a second session refuses to start while
  another one holds it, and a dead session's lease expires after 5 minutes;
- a push counter (`sync.json`): a session never overwrites a copy that another session
  updated after it.

Each session also keeps the copy as it found it in `backups/` (the newest five).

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
3. Keep `CONFIG` at E1 the first time. Optionally set `SESSION_HOURS` or `MAX_TRAIN_HOURS`.
4. Choose **Runtime** > **Run all**. In the Drive pop-up, choose the account that Google Drive
   for desktop uses on your PC. If another account's Drive gets mounted, set
   `REMOUNT_DRIVE = True` and run all again.
5. After a disconnect, a pause or an out-of-memory error, choose **Run all** again. Training
   resumes from the last epoch in the same MLflow run, on the commit the run started on.
6. The last cell says whether E2 is worth running.

The notebook checks the DVC remote before pulling: it names every file `dvc.lock` asks for
that is missing. It downloads the dataset only when this machine does not already have it.
After `dvc push`, it checks that the remote holds every file of the model. Without write
access to the remote (a shared folder with Viewer access), it trains but does not push.

The notebook runs these commands, so the same run can be reproduced in any shell:

```bash
git clone https://github.com/Emgam/roadvision-project.git /content/roadvision && cd /content/roadvision
git checkout <commit>                                   # main, or the run's code.git_commit
pip install -e ".[train]" -c constraints/train.txt      # Colab's CUDA PyTorch is kept
dvc remote add --local --force --default gdrive /content/drive/MyDrive/roadvision-dvc
export ROADVISION_RUNS_DIR=/content/drive/MyDrive/roadvision/runs        # last.pt survives a disconnect
export ROADVISION_MLFLOW_DIR=/content/mlflow                             # SQLite on the local disk
export ROADVISION_MLFLOW_MIRROR=/content/drive/MyDrive/roadvision/mlflow # copied to Drive every epoch
python -m roadvision.gpu pull --if-needed               # dvc pull package (+ --tiles for E3), restore, verify
roadvision-env --train
roadvision-data inspect --subset dev50
roadvision-train run --config configs/train/colab_E1_yolo11n_dev50_640.yaml --device 0 --workers 2 --batch 16
roadvision-train evaluate --config configs/train/colab_E1_yolo11n_dev50_640.yaml --device 0
roadvision-train checkpoint --config configs/train/colab_E1_yolo11n_dev50_640.yaml
dvc add models/checkpoints/colab_E1_yolo11n_dev50_640
dvc push models/checkpoints/colab_E1_yolo11n_dev50_640.dvc
```

**Where everything ends up:**

| What | Where |
|---|---|
| Run folder: `last.pt`, `best.pt`, `metrics.json`, `coco_val/`, plots, `train.log`, `roadvision_run.json`, `environment.json` | `My Drive/roadvision/runs/<experiment>/` |
| MLflow store: parameters, per-epoch metrics, artifacts including `best.pt` and `last.pt`, whole-image evaluation | `My Drive/roadvision/mlflow/` (a copy, refreshed after every epoch; `backups/` keeps five) |
| The dev50 inspection | `My Drive/roadvision/reports/dev50_inspection.json` |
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
- the subset's selection SHA-256 (`dataset.subset_selection_sha256`) and, for E2, the SHA-256
  of the model it starts from (`model.weights_sha256`);
- the seed (`train.seed`);
- the Python, PyTorch, Ultralytics, MLflow and DVC versions;
- the GPU and `env.runtime` (`colab`, `kaggle` or `local`).

The run ID is written to `metrics.json`. `models/checkpoints/<experiment>/model.json` repeats
what is needed for the published model. The notebook changes no training parameter. One
difference is still logged: Colab's T4 trains with mixed precision, while a GTX 16xx trains
without it (`train.amp_effective`).

### Training on Kaggle (when Colab has no GPU left)

[`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) runs the same commands on
Kaggle. It can start an experiment, or continue a run that Colab started, in the same MLflow
run and on the commit the run started on. Kaggle cannot reach the Google Drive DVC remote, so
everything arrives as private Kaggle datasets:

| Kaggle input | Files | From your PC |
|---|---|---|
| `roadvision-rdd2022-yolo` | `rdd2022_yolo.zip`, `rdd2022_yolo.zip.json`, `rdd2022_yolo.files.md5` | `data\export\` (the outputs of the DVC stage `package`) |
| `roadvision-tiles1024` (E3 only) | `rdd2022_tiles1024.zip`, `.zip.json`, `.files.md5` | `data\export\` (the outputs of the DVC stage `package_tiles`) |
| `roadvision-state` | `runs\<experiment>\` folders and `mlflow\` | `G:\My Drive\roadvision\` |

The notebook checks the two small files against `dvc.lock`, then every dataset file against
`rdd2022_yolo.files.md5`, so it trains on exactly the DVC version. This works whether Kaggle
keeps the zip or unpacks it on upload. Run folders go to the saved output (`/kaggle/working`).
The MLflow store is copied there after every epoch, with the same one-writer lease as on Drive.
`SESSION_HOURS = 11` pauses before Kaggle's 12-hour limit. To continue, add the notebook's own
output as an input and **Save & Run All** again; the notebook takes the copy of each run that
got furthest.

Afterwards, copy `runs\<experiment>` and `mlflow` from the output back to
`G:\My Drive\roadvision\`. Then version the model on your PC with
`roadvision-train checkpoint`, `dvc add` and `dvc push`. The notebook's last cell prints the
exact commands.

## Serving the model

The trained model leaves PyTorch here: it is exported to ONNX, checked against the
PyTorch weights, served by a small FastAPI service and shown in a React dashboard. Only
the service and the dashboard go into Docker; neither needs PyTorch.

### Export to ONNX (Phase 7)

On a machine with the training stack (`.[train]` or `.[ml]`):

```bash
dvc pull models/checkpoints/colab_E2_yolo11n_dev50_640_continue.dvc
roadvision-model export --checkpoint models/checkpoints/colab_E2_yolo11n_dev50_640_continue
```

This writes `models/onnx/colab_E2_yolo11n_dev50_640_continue/`:

- `model.onnx`: input `images` 1×3×640×640, output (1, 8, 8400), no NMS inside;
- `model_card.json`: the file's SHA-256 and size, classes, input size, opset, the
  checkpoint it came from (weights SHA-256, MLflow run, git commit, best epoch) and the
  validation scores recorded with it.

The checkpoint folder is never written to. Version the export like a checkpoint:

```bash
dvc add models/onnx/colab_E2_yolo11n_dev50_640_continue
dvc push models/onnx/colab_E2_yolo11n_dev50_640_continue.dvc
git add models/onnx/colab_E2_yolo11n_dev50_640_continue.dvc
```

### Benchmark and check it (Phase 7)

```bash
roadvision-model benchmark --checkpoint models/checkpoints/colab_E2_yolo11n_dev50_640_continue --images 200 --split val
roadvision-train evaluate --config configs/train/colab_E2_yolo11n_dev50_640_continue.yaml --onnx models/onnx/colab_E2_yolo11n_dev50_640_continue/model.onnx
```

`benchmark` times PyTorch (`best.pt`) and ONNX Runtime on the CPU on the same images
(median, p90, images/s, file size) and reports how many PyTorch boxes ONNX Runtime
reproduces (same class, IoU ≥ 0.9). It writes `reports/benchmark/<experiment>.json`
and `.md`. Speed depends on the machine, so the report records it.

`evaluate --onnx` scores the export with the same evaluator as `best.pt` and writes
`runs/<experiment>/coco_val_onnx/` next to `coco_val/` (MLflow: `coco_onnx/val/...`
next to `coco/val/...`), so the two can be compared directly.

### Register it in the MLflow Model Registry (Phase 7)

```bash
roadvision-model register --checkpoint models/checkpoints/colab_E2_yolo11n_dev50_640_continue
```

With the same `ROADVISION_MLFLOW_DIR` / `ROADVISION_MLFLOW_MIRROR` as training, this adds
the exact `model.onnx` that is served (same bytes, same SHA-256) to the registry:

1. it is logged as an MLflow model (ONNX flavour, input/output signature, model card)
   attached to the training run named in `model.json`;
2. it becomes a version of the registered model `roadvision-detector`, tagged with its
   SHA-256, experiment, commit and recorded scores;
3. the alias `champion` moves to that version (`--alias` to choose another).

The same file registered again creates no new version. The SHA-256 tag of a version is
the one `GET /model` reports, so the registry shows which version the API serves. Open
the MLflow UI (`roadvision-train ui`, or the `mlflow` Docker service), then **Models**.

### Inference API (Phase 8)

```bash
pip install -e ".[serve]"
export ROADVISION_SERVE_MODEL=models/onnx/colab_E2_yolo11n_dev50_640_continue/model.onnx
roadvision-serve            # http://127.0.0.1:8000, interactive docs at /docs
```

In PowerShell, set the variable with `$env:ROADVISION_SERVE_MODEL = "models/onnx/..."`.
Every setting is a `ROADVISION_SERVE_*` environment variable (`.env.example` lists them).
`roadvision-serve --check` loads the model, prints what would be served and exits.

| Endpoint | Answer |
|---|---|
| `GET /health` | always 200 while the process runs; says whether a model is loaded and, if not, why |
| `GET /ready` | 200 with a model, 503 with the reason without one |
| `GET /model` | experiment, classes, input size, SHA-256, default thresholds, limits and the model card |
| `POST /predict` | multipart `file` (JPEG, PNG, BMP, WebP, or a webcam frame), optional `conf`, `iou`, `max_det` → boxes in image pixels, counts per class, timing |

```bash
curl -F "file=@road.jpg" "http://127.0.0.1:8000/predict?conf=0.25"
```

The endpoints are asynchronous: uploads are received on the event loop while decoding and
ONNX Runtime run in worker threads, so a slow inference never blocks `/health` or other
requests. Every response is a Pydantic model (`src/roadvision/serve/schemas.py`), so
`/docs` shows the request and response schemas and the error answers (400, 413, 503).

The service starts without a model and says so instead of pretending. It refuses a
`model.onnx` whose SHA-256 or classes differ from its `model_card.json`. Uploads are
limited in size (10 MB) and in decoded pixels (40 MP). Boxes are in the pixels of the
photo after its EXIF rotation, as browsers display it.

### Dashboard (Phase 9)

```bash
cd frontend
npm ci
npm run dev        # http://localhost:5173; /api/* is forwarded to http://127.0.0.1:8000
npm test           # Vitest + Testing Library
npm run build      # type check, then the production build in frontend/dist/
```

Set `ROADVISION_API_URL` before `npm run dev` if the API runs elsewhere. Drop or choose a
photo to see the damage outlined on it, a count per class, and the list of detections.

**Camera** switches to the webcam. Frames go to `/predict` one at a time, at the model's
input size: the next frame is taken when the answer to the previous one arrives, so the
rate follows the API's speed and requests never pile up. Boxes are drawn over the live
video, with the frame rate and the latency per frame. Browsers allow the camera only on
`http://localhost` or HTTPS; the camera is released on **Stop camera**, when switching
back to photos, and when the page closes.
The confidence slider filters in the browser: the dashboard asks once at 5% and hides
what is under the slider. That gives the same boxes as asking again, because a box
under the threshold can never suppress one above it. The model panel shows only what
the model card recorded.

### Docker Compose (Phase 10)

```bash
docker compose up --build      # or docker-compose up --build
```

- dashboard: http://localhost:8080 (photo upload and webcam)
- API and its Swagger UI: http://localhost:8000/docs
- MLflow UI (runs, metrics, Model Registry): http://localhost:5000

| Service | Image | Notes |
|---|---|---|
| `api` | `docker/api.Dockerfile` (Python 3.11 slim, `.[serve]`, non-root) | serves `models/onnx/${ROADVISION_EXPERIMENT}/model.onnx`, mounted read-only |
| `dashboard` | `frontend/Dockerfile` (Vite build, nginx) | forwards `/api/` to the API, so the browser sees one origin |
| `mlflow` | `docker/mlflow.Dockerfile` (MLflow pinned as for training) | mounts `${ROADVISION_MLFLOW_STORE}` read-only and serves a copy |

Ports are bound to `127.0.0.1` only. Settings come from `.env` (see `.env.example`).
Images contain code only: no dataset, no weights, no credentials (`.dockerignore` is an
allow-list). Without an exported model the stack still starts and the dashboard says
"No model is loaded" with the reason.

### Continuous integration (Phase 11)

`.github/workflows/ci.yml` runs on every push to `main` and on every pull request:

1. Python 3.11: Ruff, Black and pytest, with MLflow as pinned for training (the few tests
   that need PyTorch or Ultralytics are skipped there);
2. the dashboard: `npm ci`, type check, Vitest, production build;
3. Docker: `docker compose config`, a build of all three images, and a start of the API
   image that must answer `/health` and refuse `/ready` without a model;
4. CD, on `main` only and once the three jobs above passed: the images are published to
   the GitHub Container Registry as `ghcr.io/<owner>/roadvision-api`, `-dashboard` and
   `-mlflow`, tagged with the commit and `latest`.

The only credential is the built-in, short-lived `GITHUB_TOKEN`. The images hold code
only: the model and the MLflow store are mounted when the stack starts.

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
├── .github/workflows/  # ci.yml: lint, tests, dashboard build, Docker images (Phase 11)
├── configs/            # versioned YAML configuration (data.yaml, train/*.yaml: E0-E5, A1, smoke)
├── constraints/        # train.txt: pinned Ultralytics / MLflow versions
├── data/               # DVC-managed; see data/README.md (only ID lists go to Git)
├── docker/             # api.Dockerfile, mlflow.Dockerfile (Phase 10)
├── docs/               # classmate GPU guide, dataset preparation, experiments, handoff
├── frontend/           # React inspection dashboard + its Dockerfile and nginx config (Phase 9)
├── models/             # DVC-managed checkpoints and ONNX exports; see models/README.md
├── notebooks/          # train_colab.ipynb (Colab: DVC pull + MLflow), train_kaggle.ipynb (Kaggle inputs)
├── reports/data/       # validation report, statistics and figures (committed)
├── reports/dataset/    # split report and annotated samples (committed)
├── reports/tiling/     # tiling report and box-size comparison (committed, `tile` stage)
├── src/roadvision/     # Python package (import roadvision)
│   ├── data/           # download, validation, VOC→YOLO, split, subsets, protocols, tiling
│   ├── training/       # training, sampling, MLflow tracking, whole-image evaluation, report
│   ├── gpu.py          # `roadvision-gpu`: one command for a training machine
│   ├── models/         # ONNX export, ONNX Runtime detector, benchmark, registry (Phase 7)
│   ├── serve/          # FastAPI inference service, `roadvision-serve`  (Phase 8)
│   └── utils/          # paths, settings, config, logging, env diagnostic  (Phase 1)
├── tests/              # pytest suite for src/ (synthetic data, no download needed)
├── runs/, mlflow/      # training outputs and the MLflow store (git-ignored)
├── docker-compose.yml  # api + dashboard + mlflow
├── dvc.yaml            # data pipeline
├── pyproject.toml
└── README.md
```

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
