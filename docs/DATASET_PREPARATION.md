# Dataset preparation (project owner)

How the data for the experiments is built, versioned and shared. Each step is a DVC stage
(`dvc.yaml`); every setting lives in `configs/data.yaml`.

```
download -> validate -> convert -> subset     (dev50: lists of image IDs, in Git)
                               \-> protocols  (60/20/20: assignment of image IDs, in Git)
                               \-> package    (zip for training machines, DVC)
               download + convert -> tile -> package_tiles
```

| Stage | Output | Where it lives |
|---|---|---|
| `download` | `data/raw/RDD2022` (official figshare archive, MD5-checked) | DVC |
| `validate` | `data/interim/rdd2022` + `reports/data` | DVC + Git |
| `convert` | `data/processed/rdd2022_yolo` (80/10/10 split) + `reports/dataset` | DVC + Git |
| `subset` | `data/subsets/dev50/` (`selection.csv`, `summary.json`, `report.md`) | Git |
| `protocols` | `data/splits/p60_20_20/` (`assignment.csv`, `summary.json`) | Git |
| `tile` | `data/processed/rdd2022_tiles1024` + `reports/tiling` | DVC + Git |
| `package` | `data/export/rdd2022_yolo.zip` + `.zip.json` + `.files.md5` | DVC |
| `package_tiles` | `data/export/rdd2022_tiles1024.zip` + `.zip.json` + `.files.md5` | DVC |

Images and labels are never committed to Git: `.gitignore` blocks `data/*` except the ID
lists and READMEs. Data is versioned by DVC and shared through the remote configured per
machine in `.dvc/config.local`.

## The main split (unchanged)

`convert` groups identical and near-duplicate images (64-bit dHash, at most 3 bits apart)
into leakage groups and never splits a group. It then assigns groups to train, val and test
so that each split gets its share of every country's images and every class's objects
(`reports/dataset/README.md`):

- train: 30,703 images;
- val: 3,840 images;
- test: 3,840 images;
- zero groups spanning splits.

Re-running `convert` with the same inputs gives the same split. The new stages read it and
**never modify it**.

## Development subset `dev50`

`src/roadvision/data/subset.py`, configured under `subsets` (fraction 0.5, seed 42):

- **Training split only.** Validation and test are never subsampled, so the development and
  full modes are evaluated on identical images.
- **Geographic and rare-class aware.** Within each country, each image joins the stratum of
  its *rarest* class (rarity measured in that country). Images without objects form a
  background stratum.
- **Selection within a stratum.** Each (country, stratum) keeps `ceil(0.5 · n)` images,
  ordered by a seeded SHA-256 key, so no class disappears from any country.
- **Multi-class images.** They count for their rare class, so they protect it instead of
  diluting it.
- **Checks.** Every label is checked before selection: 5 fields, class in range,
  coordinates inside the image, positive size, and an object count equal to the manifest's.
  Any problem stops the stage.
- **Records.** `selection.csv` lists every training image: selected or not, its path in the
  converted dataset, and its original file under `raw_dir`. When the validated table is
  present, the original paths are checked against it.
- **Analyses.** `summary.json` and `report.md` compare the full training split with the
  selection:
  - images per country, and the share selected;
  - objects and images per class;
  - multi-class images per country, and class co-occurrence;
  - objects per (country, class);
  - box sizes as the network sees them at the analysis sizes (640, 960, 1024, 1280),
    including the share below 8 px.

Rebuild it with `dvc repro -s subset`; the output is byte-identical for the same inputs.

## Experimental protocol `p60_20_20`

See `docs/EXPERIMENTS.md` section 6. It uses the same groups and the same balancing as the
main split, and gets its own `split_id`. `roadvision-data verify` checks that its assignment
is unmodified and that no group spans two splits.

## Tiling

See `docs/EXPERIMENTS.md` section 4 for the method. In practice:

```powershell
roadvision-data tile-report          # box-size preview from the converted dataset only
dvc repro -s tile                    # needs data/raw/RDD2022 (dvc pull download)
roadvision-data verify --tiles
```

`reports/tiling/README.md` lists:

- how many images were tiled or kept whole, and why;
- per split: windows, tiles kept, empty tiles kept and dropped;
- for every box, whether it is complete, kept only as cut parts, or lost (by class);
- the box-size comparison.

`data/processed/rdd2022_tiles1024/` holds the following:

- `manifest.csv`: one row per tile, with its source image, window and box counts;
- `sources.csv`: one row per converted image, saying whether it was tiled;
- `summary.json`: it records the converted dataset's manifest MD5. Training and
  `verify --tiles` refuse tiles cut from another dataset version.

## Sharing with a training machine

```powershell
dvc repro -s subset protocols tile package package_tiles
roadvision-data verify
roadvision-data verify --tiles
dvc push package package_tiles
git add data/subsets data/splits reports/tiling dvc.lock
git commit -m "Data for E1-E5"
git push
```

The trainer only runs `roadvision-gpu pull --tiles`
(`docs/CLASSMATE_GPU_TRAINING_GUIDE.md`). `dvc.lock` pins the exact zips; `verify` proves
the unpacked copies match them file by file.
