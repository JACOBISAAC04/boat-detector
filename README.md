# Obstacle detector for an unmanned boat

Upload a photo or a clip of up to 20 seconds. Get back boxes around boats, buoys and other obstacles, as JSON and as an annotated copy. It runs on an ordinary laptop CPU.

> **Draft.** Results are final. The sections marked *To write* are not done yet.

## Run it

```
docker compose up --build
```

Open http://localhost:8080. Two sample inputs are in `samples/`. If port 8080 is taken, set `BOAT_PORT` first (PowerShell: `$env:BOAT_PORT=8090`, bash: `export BOAT_PORT=8090`).

## Use the API

```
curl -F "file=@samples/fishing_boat.jpg" http://localhost:8080/detect
```

| Address | Send | Get back |
|---|---|---|
| `POST /detect` | an image | `width`, `height`, `boxes` (each `x1`, `y1`, `x2`, `y2`, `score`, in original pixels), `annotated_image` |
| `POST /detect/video` | a clip | `fps`, `frames` (each `frame`, `time`, `boxes`), `annotated_video` (H.264 mp4) |
| `GET /health` | nothing | `ready`, `model`, `version`, `placeholder`, `note`, `confidence` |

Any form field name works, and so does the raw file as the request body. Add `?confidence=0.4` to change the threshold. The annotated copies are `data:` URLs, so a browser can show them directly. Bad input gets a 4xx code and `{"detail": "what went wrong"}`.

## Results

**The number to trust is Split B: 0.703 mAP50.** Its test frames come from two whole recordings that training never saw, which is closest to using the detector on a new day. Split A scores 0.855, but its random test frames are near copies of training frames: for 93% of them the most similar training frame is from the same sequence, typically 8 video frames away. In Split B that is 0%. On the nine sequences of the Split B test, model A finds 120 of the 123 obstacles in its test frames, model B 376 of 654.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.412 | 44 |
| Your model | A (random frames) | 0.855 | 49 |
| Your model | B (whole sequences) | 0.703 | 53 |
| Your model, ONNX | B (whole sequences) | 0.703 | 45 |

Timed on an Intel Core Ultra 7 155H, all four in the same Linux container: median of 200 frames, default threads, with preprocessing and NMS. The baseline and the last row use ONNX Runtime, the middle two PyTorch. With 1 thread the ONNX model takes 83 ms.

**Data:** MODD's server was down, so this is its successor **MODD2**, every 4th left-camera frame. Both of our models also trained on 1,000 COCO boat photos.

At the product's confidence (0.10), on the Split B test:

| | mAP50 | Obstacles found | False alarms on water / above it |
|---|---|---|---|
| New place (348 frames) | 0.809 | 199 of 316 | 10 / 5 |
| Harbour also seen in training, another day (323 frames) | 0.614 | 177 of 338 | 36 / 28 |
| All | 0.703 | 376 of 654 | 46 / 33 |
| *COCO baseline, all* | 0.412 | 321 of 654 | 35 / 878 |

| Obstacle size at the model's 640 px input | under 8 px | 8-16 px | 16-32 px | over 32 px |
|---|---|---|---|---|
| Found | 28 of 142 | 74 of 104 | 127 of 223 | 147 of 185 |

- **Why 16-32 px looks worse than 8-16 px:** one low grey boat, in one sequence, causes 75 of the 96 misses. Without it, 94 of 115 are found (82%).
- **The score is noisy.** It rests on two recordings, and single sequences range from 0.12 to 1.00.
- **The baseline finds more in the new place** (258 of 316), but with 185 false alarms against our 15.
- **Extra, without the COCO photos:** 0.865 on Split A and 0.475 on Split B.

## One decision and what it cost

*To write from `docs/decisions.md`, once we have results.*

## What still fails

Five failures, with the checks behind each cause, are in [results/modd2/failures.md](results/modd2/failures.md): a wooden post, a low grey boat, a tiny object on the horizon, a reflection, and a box around the whole frame. There are no pictures, because MODD2 states no licence.

## Measure it yourself

Python 3.11, with `pip install -r requirements.txt -r requirements-train.txt -r requirements-dev.txt`. Put MODD in `data/modd`.

```
python -m scripts.prepare_data --data data/modd
python -m scripts.make_splits --data data/modd
```

Training is in `training/train.ipynb` (free Colab). Then tune first, so that all four rows use the same NMS limit:

```
python -m scripts.tune --data data/modd --model models/boat_split_b.onnx --apply
python -m scripts.evaluate --data data/modd --split split_b --model models/yolo11n_coco.onnx --class-id 8 --name baseline_b
python -m scripts.evaluate --data data/modd --split split_a --model data/boat_split_a.pt --name model_a
python -m scripts.evaluate --data data/modd --split split_b --model data/boat_split_b.pt --name model_b
python -m scripts.evaluate --data data/modd --split split_b --model models/boat_split_b.onnx --name onnx_b
python -m scripts.benchmark --data data/modd --model models/boat_split_b.onnx --name onnx_b
python -m scripts.find_failures --data data/modd --model models/boat_split_b.onnx
python -m scripts.nearest_frames --data data/modd
```

Run the tests, including video: `docker build --target test -f service/Dockerfile -t boat-tests .` then `docker run --rm boat-tests`.

## AI use

Claude Code wrote the code. `docs/ai-use.md` lists each piece and how it was checked, and `docs/decisions.md` lists the choices and their costs.

## Licences and sources

- **YOLO11n and Ultralytics:** AGPL-3.0. A company shipping this product would have to publish its source code or buy an Ultralytics licence.
- **Data:** MODD, M. Kristan, V. Sulić Kenk, S. Kovačič, J. Perš, "Fast image-based obstacle detection from unmanned surface vehicles", IEEE Transactions on Cybernetics, 2016. The dataset is not in this repository.
- **Samples:** CC0 and public domain, see `samples/SOURCES.md`.
