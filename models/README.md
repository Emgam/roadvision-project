# models/

Model weights are **never** committed to Git (`*.pt`, `*.onnx`, … are git-ignored
everywhere). Selected checkpoints and ONNX exports are versioned with DVC from Phase 4 on.

```
models/
├── pretrained/     # upstream COCO-pretrained weights (e.g. yolo11n.pt), downloaded here by training, not versioned
├── checkpoints/    # selected training checkpoints (DVC-tracked, Phase 4-6)
└── onnx/           # exported inference models served by the backend (DVC-tracked, Phase 7)
```

Every ONNX export ships with `model_card.json` (SHA-256 of `model.onnx`, classes, input
size, opset, and the checkpoint, MLflow run and git commit it came from), so the API can
report exactly what it serves and refuses a file that does not match its card:

```bash
roadvision-model export --checkpoint models/checkpoints/colab_E2_yolo11n_dev50_640_continue
dvc add models/onnx/colab_E2_yolo11n_dev50_640_continue
dvc push models/onnx/colab_E2_yolo11n_dev50_640_continue.dvc
git add models/onnx/colab_E2_yolo11n_dev50_640_continue.dvc
```

During training, each run keeps its own weights in `runs/<experiment>/weights/`
(`last.pt` for resuming, `best.pt` for evaluation). Both are also stored as artifacts of
the MLflow run.

To version a finished run's model with DVC, on any machine (the Colab notebook does this
itself):

```bash
roadvision-train checkpoint --config configs/train/E1_yolo11n_640_rfs.yaml
dvc add models/checkpoints/E1_yolo11n_640_rfs
dvc push models/checkpoints/E1_yolo11n_640_rfs.dvc
git add models/checkpoints/E1_yolo11n_640_rfs.dvc
```

`models/checkpoints/<experiment>/` then holds the following:

- `best.pt`;
- `model.json`: the weights' SHA-256, the classes, the input size, the best epoch, the
  MLflow run ID, the git commit the run started on, the config file and its SHA-256, the
  seed, the dataset's DVC and manifest hashes, and the validation metrics;
- copies of `metrics.json`, `dataset.json`, `environment.json` and, if evaluated, the
  whole-image metrics.

Each experiment has its own pointer file, so models published on different machines never
conflict. Anyone with the remote gets the exact bytes back with
`dvc pull models/checkpoints/<experiment>.dvc`.
