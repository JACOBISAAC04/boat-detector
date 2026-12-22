# CV-1: Obstacle detector for an unmanned boat (RSKD Labs take-home)

Full brief: `private/brief.pdf` (gitignored). Read it once at the start of Phase 0. If this file and the brief disagree, the brief wins.
Deadline: **Sat 26 Dec 2026, 11:59 PM IST**. Target: submit by 8 PM that day. Late work is not accepted.

## How we work: Jacob is learning, not just shipping

A 45-minute review call includes a live change to this code, so Jacob must be able to explain and edit every part.

1. One phase at a time, one small step at a time. Never build a whole phase in one go.
2. Before each step, say in at most 5 lines: what we are doing, why, and one alternative we rejected.
3. Code marked **[JACOB]** he writes first. Give him the function signature and a failing test, then hints. Show a solution only if he asks.
4. For other code, write it, then point out the 2-3 lines that matter most.
5. End each phase with 3 review-call questions and one small live change. He answers before seeing yours. Correct him plainly.
6. Be token-efficient: short replies, no recaps, no reprinting whole files.
7. Jacob makes the commits himself after each working step, with specific messages. Never backdate, squash or invent history.
8. Append to `docs/decisions.md` as we go: decision, reason, cost. Append to `docs/ai-use.md`: what AI wrote, how it was checked. Both feed the README and video.
9. Never invent a number. Every number in the README comes from a script whose output is saved in `results/`.

## Scoring (100)

Product 25 | Honest testing 25 | Model and export 20 | Video 10 | Scaling answers 10 | Code and README 10

If time runs short, cut extras, never the end-to-end product or Split B.

## Target layout

```
detector/     shared package: letterbox, ONNX inference, NMS, drawing (used by eval AND service)
scripts/      prepare_data, make_splits, evaluate, benchmark, find_failures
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

## Phase 0: Setup and data (22 Dec)

- Private GitHub repo. Check `nvidia-smi`; if no usable GPU, train on Colab.
- Download `modd_dataset1.0.zip` (848 MB) from vision.fe.uni-lj.si/research/modd into `data/`. If the link is dead, email RSKD the same day.
- Inspect one `gt.mat` by hand before writing a parser. Do not assume shapes; empty and single-box frames often load differently in scipy.
- **[JACOB]** Parser: merge `largeobjects` and `smallobjects` into one class, convert to YOLO format. Check for 1-based MATLAB coordinates, boxes outside the image, zero-area boxes and frame-to-label misalignment.
- Draw 20 random frames with boxes. Jacob checks them by eye.
- Per-sequence table: frames, % empty, box count, large vs small, box-size distribution. Save it.
- Contact sheet, one frame per sequence. Write down which sequences look like the same place or day.
- Write down at least one odd thing about the data. The brief asks for it.

Done when: 20 checked images, stats table, oddities noted.

## Phase 1: Splits, scoring, baseline (22-23 Dec)

- Take every 4th frame. Both splits use the same sampled pool and similar train/val/test sizes.
- **Split A:** random frames. **Split B:** whole sequences, about 8 train / 2 val / 2 test.
- **[JACOB]** Choose Split B sequences using the stats and contact sheet, and write the reason down BEFORE any training. Test sequences must contain obstacles, ideally large and small. If two sequences look like the same scene, keep them on the same side. Never change the split after seeing test scores.
- Test that no Split B sequence appears in two sets.
- **[JACOB]** IoU function, by hand, with tests. For mAP50, use an established implementation such as pycocotools through our single script.
- Score mAP at a very low confidence threshold (0.001). Keep empty frames: they are where false alarms show up.
- Baseline: pretrained YOLO11n, COCO 'boat' class only, on Split B test. List what it can never find (buoys have no COCO class) and report recall for large and small obstacles separately.

Done when: `scripts/evaluate.py` fills the baseline row and splits are committed.

## Phase 2: Train twice (23 Dec)

- Same model, settings, epochs and seed for A and B. Two-epoch smoke test first. Each run under 2 hours.
- Choose settings on Split B validation only, then use them for both. Jacob must be able to justify each: image size, epochs, batch, learning rate, augmentation (horizontal flip yes, vertical flip no, and why).
- On Colab, save checkpoints to Drive. Commit the notebook with outputs, plus logs and curves.
- Run each test set once, at the end.
- Explain the A vs B gap in Jacob's own words. Evidence to collect: for some Split A test frames, show the nearest training frame from the same sequence side by side.
- With only 2 test sequences, the B score is noisy. Report per-sequence scores and say so.
- Customer number: Split B. Report it first everywhere.

Done when: rows A and B are filled and the gap is explained with evidence.

## Phase 3: Export and `detector/` (23-24 Dec)

- Export Split B model to ONNX without built-in NMS.
- **[JACOB]** Letterbox and its inverse (map boxes back to original pixels), with a round-trip test. This is the most likely live-change topic.
- NMS and drawing in `detector/`.
- Score the ONNX model with the same script. Expect it to be close to PyTorch; if not, suspect preprocessing (BGR/RGB, scaling, padding).
- Benchmark on Jacob's laptop CPU: warm up, 200+ frames, median and p95, pre- and post-processing included. Record CPU name and thread count. Also measure with **1 thread**, because scaling question 1 needs CPU-seconds per frame.

Done when: all four table rows are filled.

## Phase 4: Product (24 Dec, simple version running that day)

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

## Phase 5: Failures and clean-clone test (25 Dec)

- `find_failures.py` ranks Split B test misses and false alarms. Jacob picks five different kinds and writes each caption: what happened, cause visible in the image, what he would do. "Needs more data" alone is not a cause.
- Clone into a new folder, delete old images, run `docker compose up`, test every endpoint. Then repeat in GitHub Codespaces to catch "works on my machine".

## Phase 6: README, video, answers, submit (25-26 Dec)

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

- Current phase: 0 is blocked on the data, so working ahead on 3, then 4
- Done: repo set up and pushed; Python 3.11 `.venv` with pytest; `iou` signature and five failing tests in place
- Blocked: the MODD server (`vision.fe.uni-lj.si`) is down from two networks. Jacob emailed RSKD on 22 Dec. Use only the official `modd_dataset1.0.zip` or a copy RSKD supplies: no MODD2, no Kaggle copies.
- Order until the data arrives:
  1. **[JACOB]** `iou` body (not written yet)
  2. **[JACOB]** letterbox and its inverse
  3. ONNX export and the rest of `detector/`
  4. Phase 4 product
- Placeholder model for steps 3 and 4: stock COCO YOLO11n. Its output is for testing the pipeline only, never reported as our trained model. Swap in the Split B model later.
- When the data arrives: go back to Phase 0 and do Phases 0-2 in order. The split is still chosen before any training.
- Next step: letterbox signature and failing round-trip test
- Open questions: when will RSKD reply with a working link or a copy?
