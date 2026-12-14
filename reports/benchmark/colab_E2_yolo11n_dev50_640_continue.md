# Inference benchmark: colab_E2_yolo11n_dev50_640_continue

200 images, 3 warm-up runs not timed; Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 cores.

| Backend | Median ms/image | p90 ms | Mean ms | Images/s | Model MB | Agreement |
|---|---:|---:|---:|---:|---:|---|
| pytorch | 165.88 | 203.3 | 165.55 | 6.04 | 5.5 | reference |
| onnxruntime | 100.46 | 123.48 | 103.65 | 9.65 | 10.67 | 99.6% of 243 boxes |
