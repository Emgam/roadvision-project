# data/

Nothing in this folder is committed to Git except this README. Contents are produced
by the DVC pipeline (`dvc.yaml`) and versioned by the content hashes in `dvc.lock`.

## Layout

```
data/
├── archives/                    # downloaded official zips (~12.4 GB), a local cache, not versioned
├── raw/RDD2022/                 # `download` stage: labelled part of each archive, never modified
│   ├── China_Drone/train/{images,annotations/xmls}/
│   ├── China_MotorBike/train/...
│   ├── Czech/train/...
│   ├── India/train/...
│   ├── Japan/train/...
│   ├── Norway/train/...
│   └── United_States/train/...
├── interim/rdd2022/             # `validate` stage: images.csv + objects.csv (Phase 3 input)
└── processed/rdd2022_yolo/      # Phase 3: YOLO-format dataset
```

All paths come from `configs/data.yaml`. The archive cache location is machine-specific
and set with `ROADVISION_ARCHIVE_DIR`, for example a Drive folder on Colab.

## Why raw data is a pipeline output

`data/raw` is produced by the `download` stage instead of `dvc add`. As a result, any
machine (your laptop, Colab, Kaggle) rebuilds the same dataset from the official source
with `dvc repro`. The hashes in `dvc.lock` prove that the result is byte-identical, so no
dataset upload is ever needed.

Only the `train/` folders are extracted: labels for the official `test/` images were
never released. Our own train/val/test split is made from the labelled images in Phase 3.

## Disk space

About 12.4 GB of archives plus about 10 GB extracted. With
`dvc config cache.type hardlink,symlink`, DVC's cache links to these files instead of
copying them. Once `dvc repro` has succeeded you can delete `data/archives/`, but
re-running the `download` stage will then download everything again.

Norway alone is 9.9 GB (3650×2044 panoramas). For quick trials, pass
`--countries China_Drone China_MotorBike` (about 340 MB) to the commands.

## Source and licence

RDD2022, published by the CRDDC'2022 organisers:
<https://github.com/sekilab/RoadDamageDetector>. The images are licensed **CC BY-SA 4.0**:
attribution is required, and derived datasets must keep the same licence.
