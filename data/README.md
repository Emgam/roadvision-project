# data/

Nothing in this folder is committed to Git except this README and the small ID lists in
`subsets/` and `splits/`. Contents are produced by the DVC pipeline (`dvc.yaml`) and
versioned by the content hashes in `dvc.lock`.

## Layout

```
data/
├── archives/                    # the downloaded official archive (13.3 GB), a local cache, not versioned
├── raw/RDD2022/                 # `download` stage: labelled part of each archive, never modified
│   ├── China_Drone/train/{images,annotations/xmls}/
│   ├── China_MotorBike/train/...
│   ├── Czech/train/...
│   ├── India/train/...
│   ├── Japan/train/...
│   ├── Norway/train/...
│   └── United_States/train/...
├── interim/rdd2022/             # `validate` stage: images.csv + objects.csv (conversion input)
├── processed/rdd2022_yolo/      # `convert` stage: the Ultralytics dataset
│   ├── dataset.yaml             # train/val/test folders + class names (train with this file)
│   ├── manifest.csv             # per image: split, country, group, original/stored size
│   ├── images/{train,val,test}/<stem>.jpg
│   └── labels/{train,val,test}/<stem>.txt
├── processed/rdd2022_tiles1024/  # `tile` stage: 1024 px tiles of the high-resolution originals
│   ├── manifest.csv             #   per tile: split, source image, window, kept / cut / dropped boxes
│   ├── sources.csv              #   per converted image: tiled or not, and why
│   ├── summary.json             #   settings, counts, source manifest MD5
│   ├── images/{train,val,test}/<stem>__x<x0>_y<y0>.jpg
│   └── labels/{train,val,test}/<stem>__x<x0>_y<y0>.txt
├── subsets/dev50/               # `subset` stage: 50% of the TRAINING images as a list of IDs
│   ├── selection.csv            #   every training image, its stratum, `selected`, its paths (committed to Git)
│   ├── summary.json             #   shares per country and class, analyses, SHA-256 of selection.csv
│   └── report.md                #   the same, readable
├── splits/p60_20_20/            # `protocols` stage: EXPERIMENTAL 60/20/20 split (committed to Git)
│   ├── assignment.csv           #   every image: protocol split, main split, leakage group
│   └── summary.json             #   ratios, counts per split/country/class, leakage audit, split_id
└── export/                      # `package` / `package_tiles` stages: each dataset as one zip +
                                 #   .json + .files.md5 (`dvc pull package package_tiles`)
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

## Moving the dataset to Colab or Kaggle

Rebuilding the dataset on every notebook session would mean downloading 13.3 GB each time,
so the converted dataset is moved instead:

```bash
roadvision-data package                                   # on your PC
roadvision-data restore --archive /path/to/rdd2022_yolo.zip   # on the GPU machine (the notebook does this)
```

`package` writes `data/export/rdd2022_yolo.zip` (stored without compression, sorted, fixed
timestamps, so the same dataset always gives the same MD5). Next to it, it writes
`rdd2022_yolo.zip.json`, which holds the zip's MD5 and the dataset identity (DVC hash,
manifest MD5, image counts). `restore` checks the MD5 before extracting, refuses unsafe paths,
and replaces any previous copy. The identity travels inside the zip, so runs trained on
Colab log the same dataset version as runs trained on your PC.

## Disk space

The archive is 13.3 GB, plus about 10 GB once extracted. While a country packed as a
nested zip is being unpacked, that zip is written temporarily (Norway's is about 10 GB),
so keep about 35 GB free. The converted dataset adds about 3-4 GB (Norway is stored at
1280 px). With
`dvc config cache.type hardlink,symlink`, DVC's cache links to these files instead of
copying them. Once `dvc repro` has succeeded you can delete `data/archives/`, but
re-running the `download` stage will then download everything again.

The dataset is published as a single archive, so the whole 13.3 GB must be downloaded
before any country can be extracted. Once it is on disk, `--countries` limits extraction
and validation to a subset, for quick trials.

## Source and licence

RDD2022, published by the CRDDC'2022 organisers. The official permanent copy is on
[figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
(article 21431547). The older per-country Amazon S3 links in the
[GitHub README](https://github.com/sekilab/RoadDamageDetector) now answer HTTP 403.

The download is checked against the size and MD5 that figshare publishes before anything
is extracted. If the download itself keeps failing, you can download the file in a
browser from the figshare page and save it as
`data/archives/RDD2022_released_through_CRDDC2022.zip`. It is verified the same way.

Licence: the figshare record lists CC BY 4.0, and the GitHub README states CC BY-SA 4.0.
Attribute the authors, and share derived data under the same terms to satisfy both.
