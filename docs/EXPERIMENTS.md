# Experiments E0–E5: design, class balancing, tiling and evaluation

This document explains *why* each experiment exists and how its results are compared. How to
run them is in `docs/CLASSMATE_GPU_TRAINING_GUIDE.md`. **No result is reported here.** Every
number below comes from the committed dataset reports (`reports/data`, `reports/dataset`).
Training results appear only in `reports/experiments/` once `roadvision-train report` is run
on real run folders; until then they show as **Pending**.

## 1. Design rules

- **One factor per step**, so a difference in mAP has a single cause. The tests
  (`tests/training/test_dev_experiments.py`) check that the config files differ only where
  intended.
- **Same data for E1–E5.** All train on `dev50`: 50% of the training split, stratified by
  country and by the rarest class in each image (`data/subsets/dev50/report.md`). All are
  validated on the **complete** validation split (3,840 images), which is identical in every
  mode. E0 trained on the full training split, so it is the reference and not a controlled
  comparison.
- **Test split untouched** until the single final model (`evaluate --split test`).
- **Training settings:**
  - COCO-pretrained weights, at most 100 epochs, early stopping with patience 25, seed 0,
    deterministic mode;
  - SGD with lr0 0.01, set explicitly (`optimizer: auto` would silently ignore lr0 and
    momentum);
  - validation after every epoch;
  - the best validation checkpoint (`best.pt`) is the one evaluated. Its epoch and the reason
    training stopped are recorded in `metrics.json` and in MLflow.
- **Batch sizes** fit a 4 GB GPU in FP32 (Ultralytics disables AMP on GTX 16xx). Ultralytics
  accumulates gradients up to a nominal batch of 64 (`nbs`), so a smaller batch changes speed
  far more than results.

| Code | Config | Changes vs previous | Compared with |
|---|---|---|---|
| E0 | `yolo11n_baseline.yaml` (unchanged) | reference: full train split, default augmentation, batch 16 | — |
| E1 | `E1_yolo11n_640_rfs.yaml` | dev50, repeat factor sampling, `road_damage_v1` augmentation | E0 (context only) |
| E2 | `E2_yolo11s_640_rfs.yaml` | YOLO11s instead of YOLO11n | E1 |
| E3 | `E3_yolo11{n,s}_960_rfs.yaml` | winner of E1/E2 at 960 px | winner |
| E4 | `E4_yolo11{n,s}_tiles1024_rfs.yaml` | winner on 1024 px tiles of the high-resolution images | E3, winner |
| E5a | `E5a_yolo11{n,s}_640_clspw.yaml` | loss weighting (`cls_pw 0.5`) **instead of** RFS | winner |
| E5b | `E5b_yolo11{n,s}_640_unweighted.yaml` | no balancing at all (control) | winner, E5a |
| A1 | `A1_yolo11n_640_default_aug.yaml` | Ultralytics default augmentation instead of `road_damage_v1` | E1 |

The "winner" is the better of E1 and E2 on validation mAP50-95; a tie keeps YOLO11n.
`roadvision-gpu train E3` picks the matching file automatically. The balancing comparison
(E5) is run at 640 px, the cheapest setting. The balancing that wins there is carried over to
the final configuration.

## 2. Class imbalance

### Facts (committed reports)

Objects per class in the training split (`reports/dataset/split_summary.json`):

| Class | Objects |
|---|---:|
| longitudinal crack | 20,810 |
| transverse crack | 9,463 |
| alligator crack | 8,492 |
| pothole | 5,236 |

The imbalance also differs by country. Over all splits (`reports/data/dataset_stats.json`):

- India has 3,187 potholes but only 68 transverse cracks;
- the United States has 135 potholes against 6,750 longitudinal cracks;
- Norway has 461 potholes against 8,570 longitudinal cracks.

Of the 30,703 training images, 11,759 have no object at all.

### Option 1: class-aware sampling, Repeat Factor Sampling (E1–E4)

Implemented in `src/roadvision/training/sampling.py` (Gupta et al., *LVIS*, CVPR 2019):

- `f(c)` = share of training images that contain class `c`;
- `r(c) = max(1, sqrt(t / f(c)))` with threshold `t = 0.25`. Classes present in at least 25% of
  the images are never oversampled; the square root damps the effect for rare classes;
- `r(i) = max over the classes of image i of r(c)`, capped at `max_repeat = 3`. Background
  images keep `r = 1`;
- the fractional part is a seeded, platform-independent draw: an image with `r = 1.4` is
  listed once, plus once more with probability 0.4. The list is fixed for the run, so resuming
  rebuilds it exactly.

**Annotations are never changed.** Only the training image list repeats lines. Validation
and test lists are never resampled. Ultralytics reads every line of a list file, so repeats
survive. The run checks at `on_train_start` that the number of images Ultralytics loaded
equals the list length, and **stops** if it does not. An RFS experiment can therefore never
silently run unweighted. The real values are recorded in `runs/<exp>/subset/sampling.json` and
in MLflow (`sampling.repeat_factor.<class>`, `sampling.listed_images`): `f(c)`, `r(c)`, and the
class shares before and after resampling. They are computed from the labels at run time and
are not written here.

### Option 2: loss weighting, `cls_pw` (E5a)

Ultralytics added class weights for the detection classification loss in 8.4.68. The pinned
8.4.213 has them (its argument list includes `cls_pw`, default `0.0`).

- With `cls_pw` between 0 and 1, the classification loss uses normalised inverse-frequency
  class weights: rare classes weigh more per sample.
- `set_class_weights()` normalises the weights to a mean of 1.0, so the overall loss scale is
  unchanged.
- The exact weights are computed by Ultralytics' `compute_class_weights`. When the model
  exposes them, they are recorded as MLflow tags `train.class_weight.<class>`.
- `cls_pw: 0.5` in E5a is **untuned**: half-way between unweighted (0) and full inverse
  frequency (1).

Validation and inference are unaffected: the weights act only on the training loss, and the
checkpoint has the same architecture. The test
`test_every_argument_is_known_to_ultralytics` checks every argument, `cls_pw` included,
against the installed Ultralytics, so an unsupported parameter fails before training.

### Why never both

Both correct the same imbalance:

- RFS multiplies how often a rare-class image is *seen*, by `r(i)`;
- the weights multiply how much each of its rare-class predictions *counts*, by `w_c`.

Together, a rare class would be boosted by roughly `r · w` (double counting). The experiment
config refuses `data.sampling` together with `train.cls_pw > 0`
(`TrainConfig._one_rebalancing`), and every run logs which one it used as `train.balancing`
(`repeat_factor`, `cls_pw=0.5` or `none`).

### Weighted vs unweighted

E5b is the unweighted control at the same settings. Comparing E1/E2 (RFS), E5a (`cls_pw`) and
E5b (none) isolates the balancing. Every report shows **per-class AP50, AP50-95, precision,
recall and object counts**, because balancing trades frequent-class accuracy for rare-class
recall and the overall mAP alone would hide that.

## 3. Augmentation

`road_damage_v1` is used in E1–E5:

| Setting | Value |
|---|---|
| `hsv_h` | 0.015 |
| `hsv_s` | 0.5 |
| `hsv_v` | 0.3 |
| `degrees` | 5 |
| `translate` | 0.1 |
| `scale` | 0.3 |
| `shear` | 0 |
| `perspective` | 0 |
| `fliplr` | 0.5 |
| `flipud` | 0 |
| `mosaic` | 0.5 |
| `close_mosaic` | 10 |
| `mixup` | 0 |
| `copy_paste` | 0 |

Ultralytics' light Albumentations set stays at its default. The reasoning:

- milder colour and brightness jitter than the defaults (0.7 / 0.4);
- small rotations, because dashcam roads are rarely level;
- gentler scaling than 0.5, because thin cracks vanish when shrunk;
- never upside down;
- mosaic on half the batches only, because it shrinks already small objects.

Every key is a documented Ultralytics training argument, checked against the installed version
by the test above. Ultralytics augments only the training dataset; validation runs without
augmentation. A1 is the control: E1 with Ultralytics' defaults.

## 4. Tiling (E4)

**Why only Norway.** Its originals are 3643–4040 × about 2040 px. Every other country is
512–1080 px. YOLO resizes the whole image so its long side equals `imgsz`. Boxes whose shorter
side falls below 8 px (`reports/data/dataset_stats.json`, `small_after_resize`):

| Long side resized to | Norway | All countries |
|---:|---:|---:|
| 640 | 23.49% | 4.84% |
| 1024 | 9.89% | 2.02% |
| 1280 | 5.98% | 1.22% |

No other country exceeds 0.3% at 640.

**How.** `roadvision-data tile` (`src/roadvision/data/tiling.py`, settings in
`configs/data.yaml` `tiling`):

- tiles are cut from the **raw** originals, resized by 0.5 (Norway 4040×2035 → 2020×1018), into
  1024 px windows that overlap by at least 20%;
- a box cut by a tile edge is clipped and kept when at least 20% of it is inside the tile and
  the visible part is at least 2 px thick. Otherwise it is dropped *from that tile* and counted;
- every original box is reported as complete in at least one tile, kept only as cut parts, or
  lost (`reports/tiling/README.md`);
- tiles inherit the split and the leakage group of their image, so no tile of a training image
  can reach validation or test (checked by `roadvision-data verify --tiles`);
- 10% of the empty *training* tiles are kept (seeded). An empty tile that hides a dropped
  fragment is never kept. Validation and test keep every tile.

E4 trains on dev50's whole images plus the tiles of dev50's Norway images.
`reports/tiling/box_sizes.md` compares box sizes at whole-image 640 and 960 px with the tiled
input. Run `roadvision-data tile-report` to produce it; it needs no raw images.

**Training-time tiling is not SAHI.** SAHI slices images at *inference* time. It does not
change what the model learns, and its windows would not be the training windows. E4 is
trained on tiles. For a fair comparison, it is then evaluated on whole images by sliced
inference over **the same windows** (`src/roadvision/training/predict.py`):

- per-tile detections are shifted back into the image;
- detections of the same class from two overlapping tiles are merged when their intersection
  covers at least 50% of the smaller box;
- the merged box is their union, with the highest score.

## 5. Evaluation

Two kinds of validation numbers exist, and they are never mixed:

1. **Ultralytics val.** These numbers come from the validator run on `best.pt` after training
   (`runs/<exp>/metrics.json`) and from the per-epoch values in MLflow. For E4 they are measured
   on validation **tiles**, which makes them useful for choosing the checkpoint but not
   comparable with other runs.
2. **Whole-image numbers** (`roadvision-train evaluate`, `src/roadvision/training/coco_eval.py`).
   These are computed identically for every experiment, on the original validation images
   against the original labels. They follow COCO's definitions:
   - greedy matching by score;
   - 101-point interpolated AP at IoU 0.50:0.05:0.95;
   - classes without ground truth are not averaged;
   - at most 300 detections per image;
   - precision and recall are taken at the score threshold that maximises the mean F1
     (Ultralytics' convention).

   Size buckets use COCO's thresholds (32², 96²) on the box area after resizing the image's long
   side to 640 px, so they are a property of the ground truth and identical for every
   experiment. Results are also broken down per country. The inference time per image is
   measured, sliced inference included.

   These numbers differ slightly from Ultralytics' own, which integrates its curves
   differently. Compare experiments only within one column.

`roadvision-train report` builds the E0–E5 table, the per-class, per-size and per-country
tables, and the best model:

- **by quality:** the highest whole-image mAP50-95. Without whole-image numbers, it uses
  Ultralytics val, excluding E4 because those numbers are on tiles;
- **by cost:** the fastest inference among the models within 0.01 mAP50-95 of the best
  (`--tolerance`).

It reads only run folders. A missing result is written **Pending**, never estimated.

## 6. Experimental split protocol (60/20/20)

The main 80/10/10 split is never changed. If a supervisor requires 60/20/20, use protocol
`p60_20_20`: `dvc repro -s protocols`, which writes `data/splits/p60_20_20/`. It is built from
the **same leakage groups** with the same balancing algorithm, and `roadvision-data verify`
checks that no group spans two splits.

To train on it, copy an experiment file, then set:

- `data.split_protocol: p60_20_20`;
- `train_subset: null` (dev50 is defined on the main split);
- a new `experiment.name`.

Such runs log `dataset.split_id = protocol_p60_20_20_seed42` instead of
`main_80_10_10_seed42`. **Never put their metrics in the same table as main-split runs.**

## 7. After E1–E5: the final configuration

Train the chosen setting on the full training split (`train_subset: null`). Raise `epochs` to
150 (patience 30) only if the dev50 run was still improving at its end, that is if its best
epoch is close to its last epoch with `stopping_reason: max_epochs`. Then evaluate that single
model once on the test split: `roadvision-train evaluate --config ... --split test`.

## 8. Colab E4: colab_E1's recipe on the full training split (written before training)

`configs/train/colab_E4_yolo11n_full_640.yaml` is `colab_E1_yolo11n_dev50_640.yaml` with one
value changed: `train_subset: null` (30,703 training photos instead of dev50's 15,361). The
same COCO weights, 640 px, batch 16, repeat factor sampling, `road_damage_v1`, SGD
0.01 -> 0.0001, seed 0, deterministic, 30 epochs, patience 10. `tests/training/test_colab_e4.py`
fails if any other value drifts, and checks the dataset numbers below against the committed
reports.

**Hypothesis.** At a fixed model, input size and schedule, YOLO11n trained on dev50 is limited
by data: doubling the training photos raises whole-image mAP50-95 on the same validation split.

**Data** (`data/subsets/dev50/selection.csv`, `reports/dataset/split_summary.json`): 30,703
training photos, 11,759 of them background only, 44,001 boxes (20,810 longitudinal, 9,463
transverse, 8,492 alligator, 5,236 potholes); per country 8,404 Japan, 6,529 Norway, 6,163
India, 3,843 United States, 2,263 Czech, 1,920 China drone, 1,581 China motorbike. Repeat factor
sampling lists **33,355** images per epoch (dev50: 16,702); the run must log
`sampling.listed_images = 33355` and `dataset.mode = full`. Dataset: DVC
`23c3f57830157d7ed14a613e4e58025b.dir` (76,768 files), manifest
`33d87c1e5d89a39ec47d903466585882`, the same as every colab run.

**Cost.** About twice colab_E1 per epoch: about 9-10 min on a T4, 4.5-5 h for 30 epochs, peak
GPU memory as colab_E1 (same batch and input size). Two Colab sessions; it resumes.

**Comparison: the same evaluation code for every model.** After training, E1, E2 and E4 are
scored again on one machine and one commit, with a label so nothing recorded is replaced and
the E1/E2 MLflow runs are left as they are:

    roadvision-train evaluate --config <each> --label e4cmp --no-tracking --save-predictions

`roadvision-train accept` then compares the three `coco_val_e4cmp` results. Validation only:
the test split is not used to choose anything, and is scored once, for the final champion.

**Promotion conditions** (all must hold; `accept` exits 0 only then, and still registers
nothing):

| Condition | Threshold |
|---|---|
| same split, images and dataset hashes for E1, E2, E4 | identical |
| E4's recipe = E1's except `data.train_subset`; config unchanged since training | identical |
| lineage: run `best.pt` = published `best.pt` = `model.json` = ONNX card source; one MLflow run id; DVC pointers | identical |
| whole-image mAP50-95, E4 - E2 | above 0, paired-bootstrap 95% interval above 0 |
| whole-image recall | not below E2's |
| AP50-95 of every class | not below E2's by more than 0.5 point |
| mAP50-95 of every country | not below E2's by more than 1 point |
| ONNX export vs best.pt (mAP50 and mAP50-95) | within 0.2 point |
| ONNX input, output, classes | the same as E2's export (API compatible) |
| ONNX Runtime median latency, same machine | at most 10% above E2's |

Reported, not conditions: E4 - E1 (the single-factor effect of the data) with its interval;
the +1.0 point target; AP50 and country mAP50 regressions; overfitting and unstable
validation in the training curves.

**Rejection.** If the interval for E4 - E1 includes 0, the hypothesis is rejected: more data
does not help at this model size and label quality, E2 stays champion. A run that stops
before epoch 30 for any reason other than early stopping is a deviation and is reported as one.
