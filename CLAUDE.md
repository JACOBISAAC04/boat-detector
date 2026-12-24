# CV-1: Obstacle detector for an unmanned boat (RSKD Labs take-home)

Full brief: `private/brief.pdf` (gitignored). Read it once at the start of Phase 0. If this file and the brief disagree, the brief wins.
Our deadline: **Sat 26 Dec 2026, 8 PM IST**. (RSKD's form closes at 11:59 PM IST the same day.)

## How we work

A 45-minute review call includes a live change to this code, so Jacob must be able to explain and edit every part. He learns from `private/LEARN.md`.

1. Claude does all the work. No teaching, quizzes or waiting for "next" inside a prompt.
2. After each working piece, add a section to `private/LEARN.md` for a complete beginner: what we built, why, how it works in simple words, one example with real numbers, the key lines (file and function), what could go wrong, and 2 likely review-call questions with answers. Define every new term.
3. Keep `docs/decisions.md` (decision, reason, cost) and `docs/ai-use.md` (what Claude wrote, how it was checked) honest and current. Both feed the README and video.
4. Run the tests before saying something works.
5. Never invent a number. Every number in the README comes from a script whose output is saved in `results/`.
6. Jacob makes the commits. End each prompt with exact `git add` / `commit` / `push` commands, one commit per working piece. Never add `private/` or `data/`. Never backdate, squash or invent history.
7. Final replies under 15 lines: what works, what doesn't, commit commands.
8. Skip extras the brief doesn't ask for.

## Scoring (100)

Product 25 | Honest testing 25 | Model and export 20 | Video 10 | Scaling answers 10 | Code and README 10

If time runs short, cut extras, never the end-to-end product or Split B.

## Target layout

```
detector/     shared package: letterbox, ONNX inference, NMS, drawing (used by eval AND service)
scripts/      prepare_data, make_splits, evaluate, tune, benchmark, find_failures, nearest_frames
training/     Colab notebook with outputs, training logs
splits/       split_a and split_b lists, committed
service/      FastAPI model service
web/          static page
gateway/      nginx config
models/       final .onnx (a nano model is small enough to commit)
samples/      images and a clip we are allowed to share
results/      metrics JSON, plots, five failure images
tests/
docker-compose.yml
```

Gitignore: `data/`, `private/`, `runs/`, `*.pt`. Add `.gitattributes` forcing LF, because CRLF from Windows breaks shell scripts in containers.

## Settled choices (challenge one only with a reason)

- **Model:** YOLO11n via Ultralytics. Small, COCO-pretrained, exports to ONNX. Ultralytics is AGPL-3.0, which matters to a company shipping a product, so say so in the README.
- **Runtime:** service uses ONNX Runtime on CPU only. No PyTorch or Ultralytics in the service image.
- **One inference path:** evaluation and the API both call `detector/`. This is how we guarantee "the API gives the same boxes as your evaluation script".
- **One scoring script:** all four table rows are scored by the same code, not a mix of tools.

## Phase 0: Setup and data (as soon as the data arrives)

- Private GitHub repo. Check `nvidia-smi`; if no usable GPU, train on Colab.
- Download `modd_dataset1.0.zip` (848 MB) from vision.fe.uni-lj.si/research/modd into `data/`. If the link is dead, email RSKD the same day.
- Inspect one `gt.mat` by hand before writing a parser. Do not assume shapes; empty and single-box frames often load differently in scipy.
- Parser: merge `largeobjects` and `smallobjects` into one class, convert to YOLO format. Check for 1-based MATLAB coordinates, boxes outside the image, zero-area boxes and frame-to-label misalignment.
- Draw 20 random frames with boxes. Jacob checks them by eye.
- Per-sequence table: frames, % empty, box count, large vs small, box-size distribution. Save it.
- Contact sheet, one frame per sequence. Write down which sequences look like the same place or day.
- Write down at least one odd thing about the data. The brief asks for it.

Done when: 20 checked images, stats table, oddities noted.

## Phase 1: Splits, scoring, baseline (code 23 Dec afternoon, run when the data arrives)

- Take every 4th frame. Both splits use the same sampled pool and similar train/val/test sizes.
- **Split A:** random frames. **Split B:** whole sequences, about 8 train / 2 val / 2 test.
- Jacob chooses the Split B sequences (a decision, not code) using the stats and contact sheet, and the reason is written down BEFORE any training. Test sequences must contain obstacles, ideally large and small. If two sequences look like the same scene, keep them on the same side. Never change the split after seeing test scores.
- Test that no Split B sequence appears in two sets.
- IoU function, by hand, with tests. For mAP50, use an established implementation such as pycocotools through our single script.
- Score mAP at a very low confidence threshold (0.001). Keep empty frames: they are where false alarms show up.
- Baseline: pretrained YOLO11n, COCO 'boat' class only, on Split B test. List what it can never find (buoys have no COCO class) and report recall for large and small obstacles separately.

Done when: `scripts/evaluate.py` fills the baseline row and splits are committed.

## Phase 2: Train twice (straight after Phase 1)

- Same model, settings, epochs and seed for A and B. Two-epoch smoke test first. Each run under 1 hour.
- Choose settings on Split B validation only, then use them for both. Jacob must be able to justify each: image size, epochs, batch, learning rate, augmentation (horizontal flip yes, vertical flip no, and why).
- On Colab, save checkpoints to Drive. Commit the notebook with outputs, plus logs and curves.
- Run each test set once, at the end.
- Explain the A vs B gap in Jacob's own words. Evidence to collect: for some Split A test frames, show the nearest training frame from the same sequence side by side.
- With only 2 test sequences, the B score is noisy. Report per-sequence scores and say so.
- Customer number: Split B. Report it first everywhere.

Done when: rows A and B are filled and the gap is explained with evidence.

## Phase 3: Export and `detector/` (22 Dec on the placeholder, repeated for the Split B model)

- Export Split B model to ONNX without built-in NMS.
- Letterbox and its inverse (map boxes back to original pixels), with a round-trip test. This is the most likely live-change topic.
- NMS and drawing in `detector/`.
- Score the ONNX model with the same script. Expect it to be close to PyTorch; if not, suspect preprocessing (BGR/RGB, scaling, padding).
- Benchmark on Jacob's laptop CPU: warm up, 200+ frames, median and p95, pre- and post-processing included. Record CPU name and thread count. Also measure with **1 thread**, because scaling question 1 needs CPU-seconds per frame.

Done when: all four table rows are filled.

## Phase 4: Product (22-23 Dec)

Three services: nginx gateway (one address, http://localhost:8080), model service, web page.

- `POST /detect`: image in; JSON with `boxes` (each x1, y1, x2, y2, score, in original pixels) and an annotated copy.
- `POST /detect/video`: clip up to 20 s; annotated clip and boxes per frame.
- `GET /health`: model name, version, ready.
- RSKD tests every submission the same way but does not give the upload field name. Accept any multipart field name and a raw body. Document the exact response format in the README.
- Web page: upload, annotated result, confidence slider. The slider filters boxes in the browser, with no new request. Default threshold comes from Split B validation.

Traps:
- OpenCV's default mp4 output often won't play in browsers. Encode H.264 with yuv420p through ffmpeg.
- nginx default upload limit (1 MB) and 60 s timeout will break video. Raise both.
- Apply EXIF rotation to phone photos.
- Delete temporary files, including after errors.

Bad input gets a clear message and the right 4xx code, never a 500: empty file, text renamed .jpg, corrupt image, clip over 20 s, oversized file, wrong type, no file.

Samples must be shareable. MODD's terms for redistribution are not confirmed, so use Jacob's own photos or CC0/public-domain media and record the source in `samples/SOURCES.md`.

Tests: **parity test** (boxes from `/detect` match the evaluation path on the same image), bad-input tests, split-leak test.

Done when: `docker compose up` works and the parity test passes.

## Phase 5: Failures (25 Dec) and clean-clone test (26 Dec)

- `find_failures.py` ranks Split B test misses and false alarms. Jacob picks five different kinds and writes each caption: what happened, cause visible in the image, what he would do. "Needs more data" alone is not a cause.
- Clone into a new folder, delete old images, run `docker compose up`, test every endpoint.

## Phase 6: README (25 Dec), scaling answers, video, submit (26 Dec)

- **README, about one page:** run command, example API call, results table (exact columns below, Split B explained first, computer named), one decision and its cost, what still fails, AI use, licences, MODD citation (Kristan et al., IEEE Trans. Cybernetics, 2016).

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | | |
| Your model | A (random frames) | | |
| Your model | B (whole sequences) | | |
| Your model, ONNX | B (whole sequences) | | |

- **Video, 5-8 min, own voice, unlisted YouTube:** (1) start from a fresh clone, (2) a normal input, then a bad one, (3) follow one request through the code, (4) decisions, results, what AI wrote and how it was checked, (5) what still fails and what is next. Pre-build images so the start is quick, and say so.
- **Scaling answers, up to 200 words each.** Jacob drafts, Claude critiques. Use our measurements, show arithmetic, state assumptions.
  1. 20 cameras x 10 fps = 200 frames/s. Cores = 200 x single-thread CPU-seconds per frame, plus headroom. Two cuts (e.g. skip frames with tracking, INT8, smaller input), each with its cost in missed obstacles, measured if possible.
  2. 1920x1080 is 6.75x the pixels of 640x480. Compare shrink, tile and retrain; estimate time per frame.
  3. Choose 1,000 of 100,000: spread over time and conditions, remove near-duplicates, mix uncertain and random frames, hold out a labelled test part. Old waters: frozen test set and a no-regression limit.
  4. Log detections per frame, score distribution, image sharpness and contrast, against a per-camera baseline. Define the alarm and separate "empty sea" from "dirty lens".
  5. `docker save` tarballs with images pinned by digest, bundled wheels, versioned models, signed checksums verified on site, keep the previous version, acceptance test, one-command rollback.
- **Submit:** make repo public, open it and the video in a private browser window, paste the final commit ID, submit through Jacob's personal form link from the email. Never put that link in the repo. Resubmitting is allowed; only the last one is read.

## Status (update at the end of every session)

Last updated: Thu 24 Dec 2026, 11 AM IST. Reasons and costs of every decision are in `docs/decisions.md`.

**Plan**
- 24 Dec, 2 PM: Jacob makes the final dataset choice. MODD v1 if it has arrived, otherwise MODD2. No test score before that.
- 25 Dec: results, failures, README, then Jacob studies.
- 26 Dec: fresh-clone test, scaling answers, video, submit by 8 PM.

**Decided by Jacob (don't reopen)**
- MODD2 is the fallback. Every 4th left-camera frame. Always write "MODD2", never "MODD", for it.
- MODD2 Split B is **frozen**, never change it after seeing scores: train kope67 + kope81 (1,944 frames), val kope82 (324), test kope71 + kope75 (671). Report the test groups `new_place` and `harbour_seen_in_training` separately.
- Input size **640 px** and **40 epochs** for A and B. Batch 16, seed 0, AdamW 0.002, no early stop.
- NMS limit **0.50** for all four table rows, already set in `models/model.json`. Default confidence **0.15**, which goes in together with the trained model. The placeholder still has 0.25.
- If we switch to MODD v1, tune NMS and confidence again on its validation set.

**Done**
- The whole product, the scripts, the Colab notebook and a README draft (results empty).
- MODD2: data in `data/modd2`, labels checked, `data/modd2_sampled.zip` packed (also in Drive `boat/`).
- MODD2 Split B trained on Colab at 640 and 960 px (`training/train_modd2_split_b.ipynb`). Models: `data/boat_modd2_split_b_640.onnx` and `_960.onnx`, not in git.
- Validation only (kope82): `results/modd2/compare_sizes.json`, `tune.json`, `tune_nms_0.50.json`. At 640 px and NMS 0.50, mAP50 is 0.735 and confidence 0.15 finds 215 of 308 obstacles with 64 false alarms.
- **The test set has not been scored by any model, the baseline included.**
- Tests on 23 Dec: 103 passed, 1 skipped (waits for MODD v1's splits).

**Not done: Split A.** Colab's free GPU limit ran out on 23 Dec, and Jacob tries again on the morning of 24 Dec. Ask Jacob how it went.
- On Colab: `INPUT_SIZE = 640` and `EPOCHS = 40` in cell 1, then *Run all*. Split B is skipped, because it is finished in Drive. About 28 minutes.
- Only if Jacob says it is still blocked at 11 AM: make a separate `training/train_kaggle.ipynb` with the same settings and seed, not before. It needs:
  - `/kaggle/working` for output, `/kaggle/temp` for images, `/kaggle/input` for the upload. No Drive mount. `GH_TOKEN` from Kaggle's Secrets.
  - Accept the data as a zip or already unpacked, and copy it out of `/kaggle/input`, because labels are written next to the images.
  - Copy `runs/MODD2` and `export/MODD2` from Jacob's upload first, or it trains Split B again at both sizes.
  - Jacob: phone verified, internet on, T4 x2 (not P100), private dataset and notebook, *Save Version > Save & Run All*. Do a short trial run first.
  - Record the PyTorch version. Split B used 2.14.1 on Colab. If it differs, the README must say so.

**MODD v1 download**
- Not here as of 24 Dec, 10:55 AM. The server (`vision.fe.uni-lj.si`) still times out and RSKD has sent no copy. Never use a Kaggle copy.
- It saves to `data/modd_dataset1.0.zip`. While downloading, the name ends in `.part`. The latest error is in `data/last_error.txt`.
- **Is the retry alive?** It tries every 5 minutes, so `last_error.txt` should be under about 6 minutes old. During a real download, the `.part` file grows instead. It may stop when the Claude session closes. Never run two at once.
- To start it, run this in Git Bash as a background task:

```
cd "/d/boat detector/data" || exit 1
U=https://vision.fe.uni-lj.si/RESEARCH/modd/modd_dataset1.0.zip
until curl -fsSL --connect-timeout 10 --speed-limit 1000 --speed-time 60 -C - -o modd_dataset1.0.zip.part "$U" 2>last_error.txt; do sleep 300; done
mv modd_dataset1.0.zip.part modd_dataset1.0.zip
```

**Next steps with MODD2**
1. Jacob confirms the dataset at 2 PM and brings the Split A files from Drive `boat/export/MODD2`: `boat_modd2_split_a.pt`, `boat_modd2_split_b.pt` and `.onnx`, the curves, and the `.csv` and `.yaml` logs. `.pt` files go in `data/`, logs and curves in `training/logs/`. Save the notebook with its outputs, after checking it for tokens, emails and private links.
2. Put the Split B `.onnx` in `models/` and change `models/model.json` (name, version, file, `class_ids` [0], `placeholder` false, note). No test edits needed.
3. Before any test score: `python -m scripts.tune --data data/modd2 --model models/<file>.onnx --iou-threshold 0.5 --confidence 0.15 --apply`. It overwrites `results/modd2/tune.json`, so check that the numbers match `tune_nms_0.50.json`.
4. Score the four rows once each with `scripts.evaluate`: COCO baseline, A, B, B as ONNX. Then `benchmark` (all four in the same place), `find_failures`, `nearest_frames`.
5. README, once the dataset is confirmed: cite Bovcon et al. 2018 for MODD2, and give the container commands for `.pt` rows. MODD2 states no licence, so none of its frames go in the repo, failure images included, until Jacob settles that.

**Next steps with MODD v1, if it arrives and Jacob picks it**
1. `python -m scripts.prepare_data --data data/modd --inspect`, compare with "Guesses about MODD's gt.mat" in `docs/decisions.md`, prepare, Jacob checks 20 pictures, Jacob fills in `splits/split_b_config.json`.
2. Set `approved` to true, run `python -m scripts.make_splits --data data/modd`, commit, push.
3. In the notebook set `DATASET = "MODD"`, put the zip in Drive `boat/`, train B and A, tune again, then as above.

**What to report for MODD2:** mAP50 is the main score. Also recall by real size at the model's input, the two test groups, and false alarms mostly above the water line (moored boats are often unlabelled).

**Practical**
- Scripts choose their folders from the dataset: `splits/modd2`, `results/modd2`, `data/checks/modd2`.
- `.onnx` models run in `.venv-train\Scripts\python`. Windows Smart App Control blocks PyTorch, so `.pt` files need Linux: `docker build -t boat-tools - < training/export.Dockerfile` (Git Bash), then `docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate ...`. Never turn Smart App Control off.
- Docker and Windows speeds can't be compared (`in_docker` is saved in each result). Run nothing else while timing: a busy laptop once made 960 px look faster than 640 px.
- All tests: `docker build --target test -f service/Dockerfile -t boat-tests .`, then `docker run --rm boat-tests`.
- Port 8080 is used by another project (FieldOps), so start with `BOAT_PORT=8090`. Don't stop other projects' containers.
- The Colab repo clone needs the `GH_TOKEN` secret while the repo is private. Never put the token in a cell.
- The placeholder is the stock COCO YOLO11n, for testing the pipeline only. Never report it as our trained model.
