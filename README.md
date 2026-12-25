# Obstacle detector for an unmanned boat

Upload a photo or a clip of up to 20 seconds. Get back boxes around boats, buoys and other obstacles, as JSON and as an annotated copy. It runs on an ordinary laptop CPU.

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

Boxes are in original pixels (numbers shortened here). `POST /detect/video` returns `fps`, `frames` (each with its own `boxes`) and `annotated_video`. `GET /health` returns the model name, version and `ready`. Any form field name works, and so does a raw body. Bad input gets a 4xx code and `{"detail": "what went wrong"}`.

## Results

**The number I would give a customer is 0.703, Split B.** Its test frames come from two whole recordings that training never saw. It is a noisy number: single sequences range from 0.12 to 1.00, and 323 of the 671 frames show a harbour that training saw on another day.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.412 | 44 |
| Your model | A (random frames) | 0.855 | 49 |
| Your model | B (whole sequences) | 0.703 | 53 |
| Your model, ONNX | B (whole sequences) | 0.703 | 45 |

Timed on an Intel Core Ultra 7 155H, in one Linux container. The baseline and the last row use ONNX Runtime, the middle two PyTorch.

**Why A scores higher:** Frames next to each other in a video look almost the same. Split A picks frames at random, so the model is tested on near-copies of pictures it trained on: 93% of its test frames have their closest training frame in the same sequence. Split B tests on whole recordings it never saw, which is closer to a real trip. That's why it scores lower, and why I trust it.

**What the baseline can never find:** buoys, because COCO has no buoy class (at best it mistakes one for a boat).

More scores are in [docs/results.md](docs/results.md), the split lists in [splits/modd2](splits/modd2), and every command to repeat the numbers in [docs/reproduce.md](docs/reproduce.md).

## Data, and one decision with its cost

The server for MODD, the dataset in the brief, was down, so I used its successor from the same group, **MODD2**: every 4th left-camera frame. One odd thing: moored boats often have no label, so finding one counts as a false alarm.

After MODD2 alone, the model missed most ordinary boats. So I added **1,000 COCO photos of boats** to the training of both A and B. On 121 other COCO photos it then found 159 of 424 boats, up from 20. **The cost:** on the validation recording it found 12 fewer obstacles (203 of 308, not 215), and training Split A took 19 minutes instead of 13.

## What still fails

A wooden post straight ahead, a low grey boat, a tiny object on the horizon, a reflection, and a box around the whole frame. Causes and fixes are in [results/modd2/failures.md](results/modd2/failures.md), without pictures, because MODD2 states no licence.

## AI use

Claude Code wrote the code. [docs/ai-use.md](docs/ai-use.md) lists each piece and how it was checked, and [docs/decisions.md](docs/decisions.md) the choices and their costs.

## Credits and licences

- **YOLO11n and Ultralytics:** AGPL-3.0. A company shipping this product would have to publish its source code or buy an Ultralytics licence.
- **MODD2:** B. Bovcon, R. Mandeljc, J. Perš, M. Kristan, "Stereo obstacle detection for unmanned surface vehicles by IMU-assisted semantic segmentation", Robotics and Autonomous Systems, 2018. No licence stated, so no frame is in this repository.
- **COCO:** T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. Labels CC BY 4.0. The photos follow the Flickr Terms of Use, so only file names and boxes are here.
- **Samples:** CC0 and public domain, see [samples/SOURCES.md](samples/SOURCES.md).
