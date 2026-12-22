# Obstacle detector for an unmanned boat

Upload a photo or a clip of up to 20 seconds. Get back boxes around boats, buoys and other obstacles, as JSON and as an annotated copy. It runs on an ordinary laptop CPU.

> **Draft.** The MODD download server is down, so our model is not trained yet and nothing below has been measured. The product currently runs a stock COCO model as a placeholder, and `/health` says so.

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

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | | |
| Your model | A (random frames) | | |
| Your model | B (whole sequences) | | |
| Your model, ONNX | B (whole sequences) | | |

Computer: *to be filled from `results/benchmark/`*

**The number to trust is Split B.** *To write once measured: the score on unseen sequences, the gap to Split A and why, and how noisy two test sequences make it.*

## One decision and what it cost

*To write from `docs/decisions.md`, once we have results.*

## What still fails

*To write from the five Split B failures in `results/failures/`.*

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
