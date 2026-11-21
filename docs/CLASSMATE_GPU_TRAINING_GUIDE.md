# Classmate GPU training guide

How to train the RoadVision experiments E1–E5 on your own computer with an NVIDIA GPU, from
a fresh clone, on exactly the dataset version the project owner approved. Google Colab,
Kaggle and the owner's computer are not needed.

**Two roles:**

- The **project owner** prepares and shares the data once (section 0). At the end, the owner
  receives your results (section 14).
- The **trainer** (you) follows sections 1 to 14 on the GPU machine.

Every command works in **Windows PowerShell** and in **Linux (bash)**. Where the two differ,
both versions are shown. Everything goes through one command, `roadvision-gpu`. It only chains
the project's own commands (`roadvision-env`, `roadvision-data`, `roadvision-train` and `dvc`),
so each step can also be run by hand.

> Reference machine: MSI GF63 Thin, Intel Core i7, 16 GB RAM, NVIDIA GeForce GTX 1650 with
> **4 GB** of memory. Ultralytics turns mixed precision (AMP) off on GTX 16-series GPUs, so
> training runs in FP32. The experiment files are sized for this; more memory only goes faster.

---

## 0. Project owner: share the data once

On the owner's PC (Windows), in the project folder, with `.venv` active and DVC connected to
the shared Google Drive folder (`dvc remote add --local -d gdrive "G:\My Drive\roadvision-dvc"`,
using the path Explorer shows).

1. **Have the inputs locally.** The tiling stage reads the *raw* originals, because the
   converted copies are already downscaled to 1280 px. If `data/raw/RDD2022` or
   `data/processed/rdd2022_yolo` is missing, run `dvc pull download validate convert`. This
   needs a remote that holds them; otherwise run `dvc repro convert`, which downloads 13 GB.
   Then check:

   ```powershell
   dvc status
   roadvision-data verify --quick
   ```

2. **Preview the effect of tiling.** This takes a few seconds and needs no raw images:

   ```powershell
   roadvision-data tile-report
   ```

   It writes `reports/tiling/box_sizes.md`, which shows the boxes as the network sees them at
   whole-image 640 and 960 px and with 1024 px tiles.

3. **Build only the new stages.** `-s` runs only the named stages, so the 80/10/10 split is
   never rebuilt:

   ```powershell
   dvc repro -s subset protocols tile package package_tiles
   roadvision-data verify
   roadvision-data verify --tiles
   ```

   Both must end with `dataset VERIFIED`. The stages write these files:

   - `data/subsets/dev50/`: summary, report and selection;
   - `data/splits/p60_20_20/`: the experimental split;
   - `reports/tiling/README.md`: tiles per split, and what happened to every box;
   - the zip of each dataset, under `data/export/`.

   Note the size of `data/export/rdd2022_tiles1024.zip` for the trainer.

4. **Upload, commit and publish.**

   ```powershell
   dvc push package package_tiles
   git add configs constraints data/subsets data/splits reports/tiling docs src tests dvc.yaml dvc.lock pyproject.toml README.md .gitignore
   git commit -m "Tiling, class balancing, E-series experiments, whole-image evaluation"
   git push
   ```

   Wait until Google Drive for desktop shows the upload as finished. The converted dataset
   alone is about 4.7 GB.

5. **Hand over the E0 reference.** E0 (`yolo11n_baseline.yaml`) was trained on Colab and is
   not retrained. Copy its run folder `runs/A_yolo11n_baseline/` (with `metrics.json` and
   `weights/best.pt`) into the shared Drive folder. The trainer puts it in her `runs/`, so the
   report can show E0 next to E1–E5.

---

## 1. Prerequisites

| Need | Check |
|---|---|
| NVIDIA GPU, recent driver | `nvidia-smi` lists the GPU, with "CUDA Version" 12.6 or higher |
| Python 3.11 (3.12 and 3.13 also work) | `py -3.11 --version` (Windows) / `python3.11 --version` (Linux) |
| Git | `git --version` |
| Access to the shared `roadvision-dvc` Drive folder | it appears under "Shared with me" |
| Google Drive for desktop (Windows) or rclone (Linux) | section 5 |
| Free disk space | dataset zip 4.7 GB plus the unpacked copy 4.7 GB; the tiles zip (size from the owner) plus its unpacked copy; Python environment about 6 GB; training outputs |

## 2. Get the code

Use either the Git repository or the handoff ZIP `roadvision_gpu_training_ready.zip`.

```powershell
git clone <repository URL> roadvision
cd roadvision
```

With the ZIP, first check it is intact. The SHA-256 is in
`roadvision_gpu_training_ready_SHA256.txt`.

```powershell
Get-FileHash roadvision_gpu_training_ready.zip -Algorithm SHA256
Expand-Archive roadvision_gpu_training_ready.zip -DestinationPath .
cd roadvision
```

```bash
sha256sum -c roadvision_gpu_training_ready_SHA256.txt
unzip roadvision_gpu_training_ready.zip && cd roadvision
```

`ARCHIVE_MANIFEST.sha256` inside the folder lists the SHA-256 of every file.

## 3. Create the Python environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

All the commands that follow assume the environment is active.

## 4. Install PyTorch with CUDA, then the project

Install PyTorch first, from the CUDA index. A GTX 1650 (compute capability 7.5) works with the
CUDA 12.6 build. For other setups, get the command from <https://pytorch.org/get-started/locally/>.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pip install -e ".[train]" -c constraints/train.txt
```

The second line must print `True` and the GPU name. `constraints/train.txt` pins Ultralytics
8.4.213 and MLflow 3.18.0, the versions of the E0 baseline. These commands are the same on Linux.

## 5. Connect DVC to the shared Google Drive folder

There is no API key or password: DVC reads the shared folder like any folder on disk.

**Windows.** Install [Google Drive for desktop](https://www.google.com/drive/download/) and
sign in. In drive.google.com, open **Shared with me**, right-click `roadvision-dvc`, then
**Organize** > **Add shortcut** > **My Drive**. In Explorer, right-click the folder, then
**Offline access** > **Available offline**. Then:

```powershell
dvc remote add --local -d gdrive "G:\My Drive\roadvision-dvc"
```

**Linux.** Mount the folder with [rclone](https://rclone.org/drive/). Create a remote named
`gdrive` with `rclone config`, then:

```bash
mkdir -p ~/gdrive-roadvision-dvc
rclone mount gdrive:roadvision-dvc ~/gdrive-roadvision-dvc --drive-shared-with-me --vfs-cache-mode full &
dvc remote add --local -d gdrive ~/gdrive-roadvision-dvc
```

`--local` writes `.dvc/config.local`, which Git never sees.

## 6. Check the machine

```powershell
roadvision-gpu check
```

This reports Python, PyTorch, Ultralytics, MLflow, CUDA, the GPU and its memory, the CPU, RAM,
the DVC remote and the dataset. Any `FAIL` must be fixed first. On a GTX 1650 two `WARN` rows
are expected: mixed precision off, and 4 GB of GPU memory. Before the data is pulled, the
dataset row fails; that is normal at this point.

## 7. Download and verify the datasets

```powershell
roadvision-gpu pull --tiles
```

This runs `dvc pull package package_tiles`, then `roadvision-data restore` for each zip, then
`roadvision-data verify` and `verify --tiles`. Both verifications must end with
`dataset VERIFIED`. Without `--tiles`, only the converted dataset is pulled; that is enough for
everything except E4.

`verify` proves the following:

- each zip has the MD5 recorded in `dvc.lock`, which came with the code;
- the manifest and split counts are the approved ones (30,703 / 3,840 / 3,840 images);
- no near-duplicate group spans two splits;
- every file has its recorded MD5, with nothing missing or added;
- dev50 and the 60/20/20 protocol belong to this dataset;
- the tiles were cut from this exact dataset version.

Training repeats the fast checks before every session. Do not run `dvc repro` here: the raw
data is not on this machine, and it is not needed.

To run the steps by hand:

```powershell
dvc pull package package_tiles
roadvision-data restore --archive data/export/rdd2022_yolo.zip
roadvision-data restore --archive data/export/rdd2022_tiles1024.zip
roadvision-data verify
roadvision-data verify --tiles
```

Optional pipeline test, with meaningless results: 1 epoch on 64 images.

```powershell
roadvision-train run --config configs/train/smoke.yaml --device 0 --workers 0
```

## 8. The experiments

See `docs/EXPERIMENTS.md` for the reasoning. Each step changes one factor:

| Code | What changes | Model | imgsz | Data | Class balancing | Batch (4 GB) |
|---|---|---|---:|---|---|---:|
| E0 | reference, already trained on Colab | YOLO11n | 640 | full train, default augmentation | none | 16 |
| **E1** | improved sampling + road-damage augmentation | YOLO11n | 640 | dev50 | repeat factor sampling | 8 |
| **E2** | model size | YOLO11s | 640 | dev50 | RFS | 4 |
| **E3** | image size, winner of E1/E2 | n or s | 960 | dev50 | RFS | 4 / 2 |
| **E4** | tiling, winner of E1/E2 | n or s | 1024 | dev50 + tiles | RFS | 4 / 2 |
| E5a (optional) | loss weighting instead of RFS | n or s | 640 | dev50 | `cls_pw 0.5` | 8 / 4 |
| E5b (optional) | no balancing (control) | n or s | 640 | dev50 | none | 8 / 4 |
| A1 (optional) | Ultralytics default augmentation (control for E1) | YOLO11n | 640 | dev50 | RFS | 8 |

All of them have these settings in common:

- COCO-pretrained weights, at most 100 epochs, early stopping after 25 epochs without
  improvement, seed 0;
- validation on the **complete** validation split after every epoch;
- the best validation checkpoint (`best.pt`) is the one evaluated.

`roadvision-gpu list` shows every experiment and its status.

**Order:** E1 and E2 first. `E3`, `E4` and `E5*` then pick the YOLO11n or YOLO11s file from
the better of E1 and E2 on validation mAP50-95 (a tie keeps YOLO11n). `--model n` or
`--model s` overrides that choice.

**Time.** Nothing here has been measured on a GTX 1650 yet. After the first epoch of E1, the log
and MLflow (`time/epoch_s`) show the real epoch time; 100 times that is the worst case, and
early stopping usually ends sooner. For planning only: YOLO11s is slower per epoch than YOLO11n,
and an image of 960 px or 1024 px has 2.25 or 2.56 times the pixels of 640 px, so expect
roughly that much more time per image. Keep the laptop plugged in and well ventilated.

## 9. Train

```powershell
roadvision-gpu train E1 --device 0 --workers 4
roadvision-gpu train E2 --device 0 --workers 4
roadvision-gpu train E3 --device 0 --workers 4
roadvision-gpu train E4 --device 0 --workers 4
```

The commands are the same on Linux. Each one first prints the exact `roadvision-train run ...`
command it runs; add `--dry-run` to see it without training. Each run goes through these steps:

1. validates the experiment file and refuses the CPU;
2. checks the dataset, dev50, the tiles and the 60/20/20 protocol where relevant;
3. writes the image lists;
4. opens or continues one MLflow run;
5. trains, then validates `best.pt`.

Options:

- `--batch N` sets a smaller batch after a CUDA out-of-memory error;
- `--session-hours H` pauses cleanly before H hours are used up (exit code 3; run the same
  command again to continue);
- `--restart` trains a finished experiment again, keeping the old folder.

**Interrupting is safe.** Ctrl+C, a crash or a reboot lose at most the current epoch. Run the
same command again to resume in the same MLflow run. A run never resumes onto another dataset,
subset, tiling or sampling. If something changed, it refuses with a message.

**Sampling check.** With repeat factor sampling, rare-class images appear several times in the
training list. At the start of training, the run checks that Ultralytics loaded exactly that
many images. If not, it stops with "repeated lines were dropped", so an RFS experiment can
never silently train unweighted.

## 10. Monitor training in MLflow

In a second terminal, from the project folder with the environment active:

```powershell
roadvision-train ui
```

Open <http://127.0.0.1:5000>. Each experiment is one run:

- **Parameters:**
  - model, imgsz, epochs, batch and augmentation;
  - balancing (`train.balancing`), `data.sampling.*` and the repeat factor of each class;
  - dataset name, MD5s and mode (`development:dev50`);
  - `dataset.split_id` (`main_80_10_10_seed42`);
  - for E4, tiling (`dataset.tiles*`);
  - git commit;
  - Python, PyTorch, Ultralytics, MLflow, GPU, CUDA, CPU and RAM.
- **Per-epoch metrics:**
  - losses and learning rates;
  - precision, recall, mAP50 and mAP50-95;
  - `time/epoch_s`;
  - `gpu/mem_reserved_gb` (peak GPU memory of the epoch).
- **Final metrics:**
  - per-class AP50, AP50-95, precision and recall;
  - training time and latency;
  - `final/best_epoch` and `final/gpu_mem_peak_gb`;
  - after `evaluate`, `coco/val/...` (section 11).
- **Tags:**
  - `train.amp_effective`, `train.batch_effective` and `train.images_loaded`;
  - `train.stopping_reason`: `early_stopping`, `max_epochs`, `paused`, `interrupted` or `failed`;
  - `train.class_weight.*`, when Ultralytics exposes the `cls_pw` weights.
- **Artifacts:** `best.pt`, `last.pt`, the experiment file, `train.log`, `results.csv`, the
  plots, `metrics.json`, the dev50 selection and `sampling.json`.

The store is `mlflow/` in the project folder, on your disk. Never put it in a synced Google
Drive folder, and never let two computers write the same `mlflow.db`. `nvidia-smi -l 5` shows
the GPU load.

## 11. Evaluate on whole images and compare

```powershell
roadvision-gpu evaluate E1
roadvision-gpu evaluate E2
roadvision-gpu evaluate E3
roadvision-gpu evaluate E4
roadvision-gpu evaluate E0      # after copying runs/A_yolo11n_baseline from the owner
roadvision-gpu report
```

`evaluate` scores `best.pt` on the **whole** validation images, the same way for every
experiment. For E4, the Norway images are predicted tile by tile with the training windows, and
the results are merged back. This matters because Ultralytics' own validation of E4 ran on
tiles, so its numbers cannot be compared directly. `evaluate` writes, for each experiment:

- `runs/<experiment>/coco_val/metrics.json`, with overall results, per class (AP50, AP50-95,
  precision, recall, objects), per size (small, medium, large) and per country;
- the measured inference time;
- the same numbers in MLflow, under `coco/val/...`.

`report` writes `reports/experiments/README.md` with the following:

- the E0–E5 table, with mAP50, mAP50-95, epochs, stopping reason, training time, s/epoch,
  GPU memory and ms/image;
- per-class, per-size and per-country tables;
- the best model by quality, and the cheapest one within 0.01 mAP50-95 of it.

A missing result shows as **Pending**; no value is ever estimated. Keep `--split test` for
the single final model at the very end.

## 12. Find the results

- `runs/<experiment>/weights/best.pt`: the best validation checkpoint (`last.pt` is the last
  epoch).
- `runs/<experiment>/metrics.json`: final validation metrics, plus a `training` block with
  epochs, best epoch, stopping reason, time and GPU memory.
- `runs/<experiment>/coco_val/metrics.json`: whole-image metrics.
- `runs/<experiment>/subset/`: the exact image lists and `sampling.json`.
- `runs/<experiment>/train.log` and `roadvision_run.json`: what happened in each session.

Weights are never committed to Git.

## 13. Export the results

```powershell
roadvision-gpu export
```

This writes `exports/roadvision-export-<date>.zip`, which contains:

- every run folder;
- a consistent copy of the MLflow store;
- `export_manifest.json`, with run IDs, statuses, epochs, validation metrics and the machine.

`roadvision-gpu export E1 E2` exports only some experiments.

## 14. Return the results to the project owner

Upload the export zip to the shared Drive folder. Never commit it to Git.

**Owner:** unzip it into the project as `mlflow-classmate/`, then run:

```powershell
roadvision-train ui --store mlflow-classmate\roadvision-export\mlflow
```

Copy the run folders into `runs/` and run `roadvision-train report --out reports/experiments`.
Keep the store separate from your own `mlflow/`: MLflow cannot merge two SQLite stores.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| **CUDA unavailable** (`check`: `torch device FAIL`; `train`: "PyTorch sees no CUDA GPU") | If it says *no CUDA support*, the CPU build of PyTorch is installed: `pip uninstall -y torch torchvision`, then reinstall from the CUDA index (section 4). If it says *update the NVIDIA driver*, install the latest driver and reboot. On a laptop, plug in the charger and set Windows graphics to "High performance" for Python. |
| **CUDA out of memory** | Run the same command with `--batch` halved (8 → 4 → 2). Results barely change, because Ultralytics accumulates gradients up to a batch of 64. Close other GPU programs. Lower `--workers` if *system* RAM is full. |
| **"E1 and E2 must both be finished"** | E3, E4 and E5 follow the E1/E2 winner. Finish both first, or force a size with `--model n` or `--model s`. |
| **"repeated lines were dropped"** | This Ultralytics version deduplicates image lists, so RFS cannot work through lists. Check `pip show ultralytics` against `constraints/train.txt`, and reinstall with `-c constraints/train.txt`. |
| **"tiles ... cut from another dataset version"** / `tiles: source FAIL` | The tiles and the converted dataset do not match. Pull and restore both again (`roadvision-gpu pull --tiles`). |
| **Missing dataset** (`dataset not found`) | `roadvision-gpu pull` (add `--tiles` for E4). |
| **DVC cannot reach the remote** | Check that Drive for desktop is running and signed in, that the shortcut is in My Drive, that the folder is available offline, and that the quoted path in `dvc remote add --local` is exactly the one Explorer shows. "Missing on remote" means the owner's upload has not finished. |
| **Checksum mismatch** (`archive FAIL`, `files FAIL`) | Delete the zip in `data/export/` and run `roadvision-gpu pull` again. `restore` replaces the unpacked folder. |
| **"started on ... Resuming would mix"** or **"other image lists"** | The run started on other data. Restore the original data, or use `--restart` (the old folder is kept as `<name>.old-<time>`). |
| **MLflow problems** ("database is locked", schema errors) | Start the UI from the project folder. Never sync `mlflow/`. For schema errors, reinstall with `-c constraints/train.txt`. |
| **Interrupted training** | Run the same `roadvision-gpu train ...` command again. |
| **Dataloader hangs on Windows** | Use `--workers 2`, then `--workers 0`. |
| **E0 refuses to train** | Intended. E0 is the Colab reference: copy its run folder instead. |
