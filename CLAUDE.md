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

**Plan**
- 23 Dec night: prepare MODD2 as the fallback, and train it on Colab as a head start.
- 24 Dec, 2 PM: Jacob decides. MODD v1 if it has arrived, otherwise MODD2. Then train.
- 25 Dec: results, failures, README, then Jacob studies.
- 26 Dec: fresh-clone test, scaling answers, video, submit by 8 PM.

**Now**
- Done: the whole product; data, split, scoring, tuning, benchmark and failure scripts; Colab notebook; README draft.
- Done for MODD2: every 4th left frame downloaded to `data/modd2`, labels parsed, checks drawn, `data/modd2_sampled.zip` packed. See "MODD2" entries in `docs/decisions.md`.
- Jacob checked the 20 MODD2 frames and approved Split B for MODD2 on 23 Dec: train kope67 + kope81, val kope82, test kope71 + kope75. **Frozen: never change it after seeing scores.** Report the test groups `new_place` and `harbour_seen_in_training` separately.
- Done: MODD2 Split B trained on Colab at 640 and 960 px, 40 epochs each (`training/train_modd2_split_b.ipynb`), and compared on validation (`results/modd2/compare_sizes.json`).
- Input size: **640 px**, chosen by Jacob on 23 Dec. `INPUT_SIZE = 640` is set in the notebook.
- **Not trained yet:** Split A at 640 px. Colab's free GPU limit ran out on the night of 23 Dec. Jacob tries again on the morning of 24 Dec. If it is still blocked at 11 AM, Claude makes a separate `training/train_kaggle.ipynb` (same settings and seed), not before.
- NMS limit **0.50** and confidence **0.15**, chosen by Jacob on 23 Dec on kope82. NMS 0.50 is already in `models/model.json` and is used for all four table rows. Confidence 0.15 goes in when the trained model replaces the placeholder, before any test score: `scripts.tune --iou-threshold 0.5 --confidence 0.15 --apply`.
- **Waiting for Jacob:** the final choice of dataset at 2 PM on 24 Dec. No test score before that.
- Scripts see the dataset from its folders. MODD2 outputs go to `splits/modd2`, `results/modd2`, `data/checks/modd2`. Always write "MODD2", never "MODD", for it. The README stays unchanged until Jacob confirms the dataset. With MODD2, cite Bovcon et al. 2018.
- Next steps after approval:
  1. MODD v1 only: `python -m scripts.prepare_data --data data/modd --inspect`, compare with "Guesses about MODD's gt.mat" in `docs/decisions.md`, prepare, check 20 pictures, fill in `splits/split_b_config.json`.
     Then set `approved` to true, run `python -m scripts.make_splits --data data/modd`, commit, push. (MODD2: done.)
  2. `training/train.ipynb` on Colab: set `DATASET`, put the zip in Drive in `boat/`. The repo is private, so Colab needs a `GH_TOKEN` secret.
  3. MODD2 only: the notebook trains Split B at 640 and 960 px, then stops. Run `scripts.compare_sizes` on the laptop (Split B validation only). Jacob weighs mAP50 against CPU time and writes the choice in `docs/decisions.md`. Set `INPUT_SIZE`, run all again: it trains Split A.
  4. `tune --apply` (MODD2: with the two values above) BEFORE scoring anything on a test set, so all four rows (baseline too) share one NMS limit. Then the four rows, benchmark, failures, nearest frames.
- MODD2 reporting: mAP50 is the main score. Also give recall by real size at the model's input, the two test groups, and false alarms mostly above the water line (moored boats are often unlabelled).
- The scripts run in `.venv-train` for `.onnx` models. Since 23 Dec, Windows Smart App Control also blocks PyTorch there, so ONNX export and everything with a `.pt` file runs in Linux: `docker build -t boat-tools - < training/export.Dockerfile` (Git Bash), then `docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate ...`. Never turn Smart App Control off.
- Speeds in Docker and on Windows can't be compared. Benchmark all four table rows in the same place (`in_docker` is saved in each result). The README commands for `.pt` rows must say this too.
- Swapping the model: add the `.onnx` file and change `models/model.json`. No test edits needed.
- On Jacob's laptop port 8080 is used by another project (FieldOps), so start with `BOAT_PORT=8090`.
- Blocked: the MODD v1 server (`vision.fe.uni-lj.si`) is still down and RSKD has sent no copy. A retry runs in the background. No Kaggle copies.
- Tune the NMS limit and confidence on Split B validation only, never on the sample clip. If we switch to MODD v1, tune again.
- Placeholder model: stock COCO YOLO11n, for testing the pipeline only, never reported as our trained model. Swap in the Split B model later.
