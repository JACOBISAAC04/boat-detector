# Obstacle detector for an unmanned boat

Upload a photo or a clip of up to 20 seconds. Get back boxes around boats, buoys and other obstacles, as JSON and as an annotated copy. It runs on an ordinary laptop CPU.

**Data:** the server for MODD, the dataset in the brief, was down, so I used its successor from the same group, **MODD2**: every 4th left-camera frame. I added 1,000 COCO photos of boats, because after MODD2 alone the model missed most ordinary boats. One odd thing about MODD2: moored boats often have no label, so finding one counts as a false alarm.

## Run it

```
docker compose up --build
```

Open http://localhost:8080. Two sample inputs are in `samples/`. If port 8080 is taken, set `BOAT_PORT` first (PowerShell: `$env:BOAT_PORT=8090`, bash: `export BOAT_PORT=8090`).

## Use the API

```
curl -F "file=@samples/fishing_boat.jpg" http://localhost:8080/detect
```

```json
{"width": 1280, "height": 960,
 "boxes": [{"x1": 440.4, "y1": 359.6, "x2": 1105.2, "y2": 761.6, "score": 0.593}],
 "annotated_image": "data:image/jpeg;base64,..."}
```

The list is in `boxes`, in original pixels (numbers shortened here). `POST /detect/video` takes a clip and returns `fps`, `frames` (each with its own `boxes`) and `annotated_video`. `GET /health` returns the model name, version and `ready`. Any form field name works, and so does the raw file as the body. Bad input gets a 4xx code and `{"detail": "what went wrong"}`.

## Results

**The number I would give a customer is 0.703, Split B.** Its test frames come from two whole recordings that training never saw, which is closest to a new day at sea.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.412 | 44 |
| Your model | A (random frames) | 0.855 | 49 |
| Your model | B (whole sequences) | 0.703 | 53 |
| Your model, ONNX | B (whole sequences) | 0.703 | 45 |

Timed on an Intel Core Ultra 7 155H, in one Linux container. The baseline and the last row use ONNX Runtime, the middle two PyTorch.

- **Why A scores higher:** its test frames are near copies of training frames. For 93% of them the most similar training frame is from the same sequence, typically 8 video frames away. In Split B that is 0%.
- **What the baseline can never find:** buoys, because COCO has no buoy class (at best it mistakes one for a boat). It also finds only 1 of the 142 obstacles under 8 px (at the model's input). My model finds 28.
- **The score is noisy:** it rests on two recordings, and single sequences range from 0.12 to 1.00. Also, 323 of its 671 frames show a harbour that training saw on another day.

Scores by place and by obstacle size are in [docs/results.md](docs/results.md).

## One decision and what it cost

The 1,000 COCO boat photos went into the training of both A and B. On 121 other COCO photos, the model then found 159 of 424 boats, up from 20. **The cost:** on the validation recording it found 12 fewer obstacles (203 of 308, not 215), and training Split A took 19 minutes instead of 13 on the same type of GPU.

## What still fails

Five failures and their causes are in [results/modd2/failures.md](results/modd2/failures.md): a wooden post, a low grey boat, a tiny object on the horizon, a reflection, and a box around the whole frame. There are no pictures, because MODD2 states no licence.

## Measure it yourself

The download (775 MB) needs Python 3.11. The rest runs in a tools container. This scores the last row of the table:

```
pip install -r requirements.txt -r requirements-dev.txt
python -m scripts.fetch_modd2 --data data/modd2
docker build -t boat-tools -f training/export.Dockerfile training
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.prepare_data --data data/modd2 --no-pictures
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_b --model models/boat_modd2_coco_split_b_640.onnx --name onnx_b --results data/check
```

In Git Bash on Windows, first run `export MSYS_NO_PATHCONV=1`. The two PyTorch rows need this container too, and their `.pt` files, which [training/train_modd2_coco.ipynb](training/train_modd2_coco.ipynb) makes. All other commands, and the tests, are in [docs/reproduce.md](docs/reproduce.md).

## AI use

Claude Code wrote the code. [docs/ai-use.md](docs/ai-use.md) lists each piece and how it was checked, and [docs/decisions.md](docs/decisions.md) lists the choices and their costs.

## Licences and credits

- **YOLO11n and Ultralytics:** AGPL-3.0. A company shipping this product would have to publish its source code or buy an Ultralytics licence.
- **MODD2:** B. Bovcon, R. Mandeljc, J. Perš, M. Kristan, "Stereo obstacle detection for unmanned surface vehicles by IMU-assisted semantic segmentation", Robotics and Autonomous Systems, 2018. It states no licence, so no frame is in this repository.
- **COCO:** T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. Its labels are CC BY 4.0. The photos follow the Flickr Terms of Use, so only file names and boxes are here.
- **Samples:** CC0 and public domain, see [samples/SOURCES.md](samples/SOURCES.md).
