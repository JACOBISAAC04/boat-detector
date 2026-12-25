# Obstacle detector for an unmanned boat

Upload a photo or a clip of up to 20 seconds, get back boxes around obstacles as JSON and an annotated copy. It runs on a laptop CPU.

**Dataset used: MODD2**, not MODD. The MODD link was down, and RSKD approved MODD2, its successor from the same group. One odd thing in it: moored boats often have no label, so finding one counts as a false alarm.

## Run it

```
docker compose up --build
```

Open http://localhost:8080. Two sample inputs are in `samples/`. For another port, first run `$env:BOAT_PORT=8090` (PowerShell) or `export BOAT_PORT=8090` (bash).

## Use the API

```
curl -F "file=@samples/fishing_boat.jpg" http://localhost:8080/detect
```

```json
{"width": 1280, "height": 960,
 "boxes": [{"x1": 440.4, "y1": 359.6, "x2": 1105.2, "y2": 761.6, "score": 0.593}],
 "annotated_image": "data:image/jpeg;base64,..."}
```

Boxes are in original pixels (shortened here). `POST /detect/video` returns `fps`, `frames` (each with `boxes`) and `annotated_video`. `GET /health` returns the model name, version and `ready`. Any form field name or a raw body works. Bad input gets a 4xx code and `{"detail": "what went wrong"}`.

## Results

**The number I would give a customer is 0.703, Split B.** Its test frames come from two whole recordings that training never saw. It is a noisy number: single sequences range from 0.12 to 1.00, and 323 of the 671 frames show a harbour that training saw on another day.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.412 | 44 |
| Your model | A (random frames) | 0.855 | 49 |
| Your model | B (whole sequences) | 0.703 | 53 |
| Your model, ONNX | B (whole sequences) | 0.703 | 45 |

Timed on an Intel Core Ultra 7 155H, in one Linux container. Rows 1 and 4 use ONNX Runtime, rows 2 and 3 PyTorch.

**Why A scores higher:** It's a bit like an exam where you've already seen most of the questions. In a video, one frame looks almost the same as the next. Split A picks frames at random, so nearly every test frame has a close copy in training: for 93% of them, the closest training frame is from the same sequence. Split B is a new exam. Its test recordings were never used in training, just as a boat would face on its next trip. The score drops from 0.855 to 0.703, and the lower one is the one I trust.

**What the baseline can never find:** buoys, because COCO has no buoy class (at best it mistakes one for a boat).

More scores: [docs/results.md](docs/results.md). Split lists: [splits/modd2](splits/modd2). Commands to repeat the numbers: [docs/reproduce.md](docs/reproduce.md).

## One decision and its cost

After training on MODD2 alone (every 4th left-camera frame), the model missed most ordinary boats. So I added **1,000 COCO photos of boats** to the training of both A and B. On 121 other COCO photos it then found 159 of 424 boats, up from 20. **The cost:** on the validation recording it found 12 fewer obstacles (203 of 308, not 215), and training Split A took 19 minutes instead of 13.

## Five failures

All from the Split B test. The images are in the walkthrough video, not here, because this repository is public. Evidence: [results/modd2/failures.md](results/modd2/failures.md).

| Sequence | Frame | What happened, why, and the fix |
|---|---|---|
| kope75-00-00062200-00062500 | 00062392 | **Wooden post straight ahead, missed.** Training frames show posts without a label, so the model learned to ignore them. Fix: label them, train again. |
| kope75-00-00021500-00022160 | 00022060 | **Low grey boat, missed.** It looks flat, with little detail, and is small at 640 px. Fix: full-size tiles, stronger contrast changes in training. |
| kope71-01-00011800-00012000 | 00011836 | **Tiny object on the horizon, missed.** Only about 6x8 px at the model's input. Fix: full-size tiles along the horizon. |
| kope75-00-00021500-00022160 | 00021812 | **Reflection reported as an obstacle.** A person on the pier is mirrored in the water. Fix: train on reflections without a box. |
| kope71-01-00011520-00011800 | 00011608 | **One box around the whole frame.** The horizon tilts by 12 degrees; levelling the image removes the box. Fix: train with rotated images. |

## AI use

Claude Code wrote the code. [docs/ai-use.md](docs/ai-use.md) lists each piece and how it was checked, and [docs/decisions.md](docs/decisions.md) the choices and their costs.

## Credits and licences

- **YOLO11n and Ultralytics:** AGPL-3.0. A company shipping this must publish its source code or buy a licence.
- **MODD2:** B. Bovcon, R. Mandeljc, J. Perš, M. Kristan, "Stereo obstacle detection for unmanned surface vehicles by IMU-assisted semantic segmentation", Robotics and Autonomous Systems, 2018. No dataset frame is in this repository.
- **COCO:** T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. Labels CC BY 4.0. Photos follow the Flickr Terms of Use, so only names and boxes are here.
- **Samples:** CC0 and public domain, see [samples/SOURCES.md](samples/SOURCES.md).
