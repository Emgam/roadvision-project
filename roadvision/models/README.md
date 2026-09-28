# models/

Model weights are **never** committed to Git (`*.pt`, `*.onnx`, … are git-ignored
everywhere). Selected checkpoints and ONNX exports are versioned with DVC from Phase 4 on.

```
models/
├── pretrained/     # upstream COCO-pretrained weights (e.g. yolo11n.pt), re-downloadable, not versioned
├── checkpoints/    # selected training checkpoints (DVC-tracked, Phase 4-6)
└── onnx/           # exported inference models served by the backend (DVC-tracked, Phase 7)
```

Every exported model will ship with a metadata file (model version, class map, input
size, training run id) so the API can report exactly what it serves.
