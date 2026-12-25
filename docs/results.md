# More results

All numbers are from the final model (`yolo11n-boat-modd2-coco` 2.0.0, NMS 0.30, confidence 0.10) on the Split B test, unless a line says otherwise. The files are in `results/modd2/`.

## By place (`eval/`)

| | mAP50 | Obstacles found | False alarms on water / above it |
|---|---|---|---|
| New place (348 frames) | 0.809 | 199 of 316 | 10 / 5 |
| Harbour also seen in training, another day (323 frames) | 0.614 | 177 of 338 | 36 / 28 |
| All | 0.703 | 376 of 654 | 46 / 33 |
| *COCO baseline, all* | 0.412 | 321 of 654 | 35 / 878 |

- **The baseline finds more in the new place** (258 of 316), but with 185 false alarms against our 15.
- **Many false alarms above the water line may be real boats,** because moored boats often have no label.

## By obstacle size at the model's 640 px input (`eval/`)

| | under 8 px | 8-16 px | 16-32 px | over 32 px |
|---|---|---|---|---|
| Our model | 28 of 142 | 74 of 104 | 127 of 223 | 147 of 185 |
| COCO baseline | 1 of 142 | 38 of 104 | 158 of 223 | 124 of 185 |

**Why 16-32 px looks worse than 8-16 px:** one low grey boat, in one sequence, causes 75 of the 96 misses. Without it, 94 of 115 are found (82%), see `miss_check.json`.

## Split A against Split B

- **Same nine sequences:** model A finds 120 of the 123 obstacles in its test frames, model B 376 of 654 (`eval/`).
- **Nearest training frame:** see `nearest_frames.json`.

## With and without the COCO photos

| | Split A mAP50 | Split B mAP50 | COCO boats found | Validation: found / false alarms |
|---|---|---|---|---|
| Without | 0.865 | 0.475 | 20 of 424 | 215 of 308 / 64 |
| With | 0.855 | 0.703 | 159 of 424 | 203 of 308 / 61 |

- **The choice was made on the last two columns only,** before any test score (`general_check.json`, at NMS 0.50 and confidence 0.15, the settings at that time). The mAP50 columns are from `eval/` and `eval_extra/`.
- **It is not proof that the photos caused the whole gain:** it is one run each, and the first B also used another PyTorch version.

## Speed (`benchmark/`, `timing_check.json`)

Median of 200 frames, with preprocessing and NMS, default threads. With 1 thread the ONNX model takes 83 ms. Costs of INT8, a smaller input, skipped frames and tiles are in `scaling.json`, on validation frames.
