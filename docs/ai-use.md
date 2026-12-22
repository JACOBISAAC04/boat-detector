# AI use

Each entry: what AI wrote, and how it was checked.

| Date | What AI (Claude Code) wrote | How it was checked |
|---|---|---|
| 2026-12-22 | `.gitignore`, `.gitattributes`, the first entries in `docs/` | `git check-ignore` on sample paths |
| 2026-12-22 | All of `iou` in `detector/boxes.py` and its five tests | Tests run and seen failing before the function was written, then passing. Claude chose the expected values from simple box arithmetic |
| 2026-12-22 | All of `detector/letterbox.py` and its tests | Round trip on four image shapes: a drawn rectangle comes back within one model pixel. Removing the padding step on purpose makes the tests fail |
| 2026-12-22 | All of `scripts/export_onnx.py` and `training/export.Dockerfile` | The script feeds one random image to PyTorch and ONNX and compares outputs: largest difference 0.005. The file also loads in ONNX Runtime on Windows |
| 2026-12-22 | `nms` and `iou_with_all` in `detector/boxes.py`, all of `detector/model.py` and `detector/draw.py`, and their tests | Unit tests. Also compared once with Ultralytics on its two sample photos (person and bus classes, confidence 0.25 and 0.01): same number of boxes, worst corner difference 0.001 pixels. One annotated image checked by eye by Claude |
| 2026-12-22 | `/health`: `service/app.py`, `service/Dockerfile`, `models/model.json` and tests | Unit test, and a real request to the running container |
| 2026-12-22 | `/detect`: `detector/images.py`, `service/uploads.py` and tests | Tests that API boxes equal `detector/` boxes, and one for each kind of bad input. Real requests to the running container, including a 60 MB upload |
| 2026-12-22 | `/detect/video`: `service/video.py` and tests | All 49 tests run in Docker. A 20 s, 600-frame clip sent to the running container gave 600 frames of boxes and an H.264 yuv420p file, with no temp files left. Not yet played in a browser |
| 2026-12-22 | Found the sample photo `samples/fishing_boat.jpg` | CC0 licence read from Wikimedia Commons' own data |
| 2026-12-22 | `draw=false` option, and tests that read `models/model.json` | All 50 tests pass in Docker. The local tests also pass on a copy whose `model.json` pretended to be a one-class trained model |
| 2026-12-22 | `web/` (page, style, script) | Automated Chrome and Edge at laptop and phone sizes: image, clip, slider, error and loading states. Clip plays, boxes follow its frames, sliding sends no request, nothing loaded from other sites. Screenshots looked at by Claude |
| 2026-12-22 | `gateway/` and `docker-compose.yml` | Started from a fresh clone on port 8090 and sent every endpoint each kind of bad input. Service-down and timeout replies checked by stopping the service and by a test copy with a 1 s limit |
| 2026-12-22 | Chose and trimmed the sample clip `samples/harbour_ships.mp4`, rewrote `samples/SOURCES.md` | Terms read on the DVIDS and Wikimedia Commons pages. Sent through http://localhost:8080 three times: 13.2 to 14.5 s, boxes in all 240 frames. Four output frames looked at by Claude |
| 2026-12-22 | Download buttons in `web/`, and a clearer gateway timeout message | Automated Chrome with the slider at 0.90: downloaded image, video and JSON were identical to the API at its default confidence. Claude looked at frame 5 of the downloaded mp4 and saw the boxes drawn. Also tried a new upload during a download, and a download with the service stopped |
| 2026-12-22 | Page served from disk, after finding why an old page was shown | Changed one line of `web/app.js`, ran `docker compose up --build`, saw the change with curl, undid it. `Cache-Control: no-cache` seen on all page files |
| 2026-12-22 | `scripts/`: prepare_data, ground_truth, make_splits, scoring, evaluate, tune, benchmark, find_failures, nearest_frames, and their tests | 82 tests pass in Docker (1 skipped until the real splits exist), with hand-worked mAP50 cases. Every script also run on a made-up dataset kept outside git. **Not yet run on real MODD data** |
| 2026-12-22 | `training/train.ipynb` | Its own cells run in a Linux container on made-up data, on a CPU with fewer epochs and smaller images. The run was killed during Split A and then continued. **Not yet run on Colab itself** |
| 2026-12-22 | README draft | Results left empty on purpose |
