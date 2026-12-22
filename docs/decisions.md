# Decisions

Each entry: the decision, the reason, and what it costs.

## 2026-12-22: Train on Google Colab, run everything else locally
- **Reason:** `nvidia-smi` is not available on the laptop (Intel Core Ultra 7 155H), so there is no usable NVIDIA GPU.
- **Cost:** Colab sessions can disconnect, so checkpoints must go to Google Drive, and the data must be downloaded there again.

## 2026-12-22: Build the export and product before the data arrives
- **Reason:** the MODD server is down from two networks. Letterbox, `detector/` and the service don't need the dataset, so stock COCO YOLO11n stands in for our model.
- **Cost:** we build before looking at the data, so some choices may need redoing, and the model must be swapped and the parity test rerun later. Copies from other sources were ruled out because we can't confirm they match the original.

## 2026-12-22: Export to ONNX inside a Linux container
- **Reason:** Windows Smart App Control blocks a file in the `onnx` package on the laptop. We left that protection on and used Docker instead. ONNX Runtime itself is not blocked.
- **Cost:** an extra image that took about 9 minutes to build the first time. An export then takes seconds.

## 2026-12-22: Submit by 24 Dec, 11 PM IST
- **Reason:** Jacob is not free on 25 or 26 Dec.
- **Cost:** two days less than RSKD allows, so each training run is kept under 1 hour and extras the brief doesn't ask for are cut.

## 2026-12-22: Write our own preprocessing, NMS and drawing in `detector/`
- **Reason:** evaluation and the API share one code path, and the service needs neither PyTorch nor Ultralytics.
- **Cost:** more code to test than using Ultralytics' built-in pipeline. The default confidence (0.25) and NMS limit (0.7) are starting values, not yet tuned on validation data.

## 2026-12-22: Return the annotated image and clip inside the JSON
- **Reason:** one request gives one complete answer, and the server keeps no result files that would need cleaning up.
- **Cost:** packing a file as text (base64) makes it about a third bigger, and the whole upload and result sit in memory. That is acceptable for 20-second clips.

## 2026-12-22: One image decoder (Pillow), in `detector/images.py`
- **Reason:** it rejects damaged files and applies phone rotation. Evaluation will use the same function, so it sees the same pixels as the API.
- **Cost:** one more dependency. Training with Ultralytics uses OpenCV to read images, so pixels there may differ very slightly.

## 2026-12-22: Model settings live in `models/model.json`
- **Reason:** swapping the placeholder for our trained model means changing one small file, not code.
- **Cost:** the file must be kept in step with the `.onnx` file by hand.

## 2026-12-22: Limits on uploads
- **Decision:** images up to 25 MB and 64 megapixels. Clips up to 200 MB, 20 s (with 0.25 s to spare), 1,250 frames and 4K.
- **Reason:** the brief sets 20 s. The other limits stop one upload from using all the memory or time.
- **Cost:** slow-motion clips (120 or 240 frames per second) near 20 s are refused.

## 2026-12-22: The gateway serves the web page itself
- **Reason:** the page is three static files, and nginx is good at serving those. Two containers instead of three.
- **Cost:** changing the page means rebuilding the gateway image.

## 2026-12-22: The page draws the boxes, not the server
- **Decision:** the page asks once for every box above 0.05, then the slider filters them in the browser. For clips it asks with `draw=false`, so the video comes back without painted boxes.
- **Reason:** the slider answers at once, with no new request.
- **Cost:** boxes under 0.05 can't be shown, the drawing code exists twice (Python and JavaScript), and full-screen video is turned off because the boxes would not follow it.

## 2026-12-22: Port 8080, changeable with `BOAT_PORT`
- **Reason:** another program may already use 8080, as on Jacob's laptop.
- **Cost:** none for normal use.

## 2026-12-22: Memory limits of 3 GB (service) and 256 MB (gateway)
- **Reason:** it must run on an 8 GB laptop. The peak we saw was 1.76 GB, with a 63-megapixel image and a 176 MB clip sent one after the other.
- **Cost:** several very large uploads at the same moment could reach the limit. Docker would then restart the service.

## 2026-12-22: Downloads from the page use the server's default confidence
- **Decision:** the annotated image or video is requested again without a confidence value when the button is pressed. The JSON download is filtered in the page at the same default (0.25).
- **Reason:** the download is exactly what the API returns, and someone who never downloads a clip doesn't wait for a second version.
- **Cost:** downloading an annotated clip takes about as long as the first run, and the download doesn't follow the slider. The page says both.

## 2026-12-22: Known issue: the 0.7 NMS limit leaves duplicate boxes
- **Seen:** on `samples/harbour_ships.mp4`, frame 5 (counting from 0) has two boxes on the small boat, with IoU 0.692. That is just under the 0.7 limit, so NMS keeps both. This is with the placeholder model.
- **Decision:** leave 0.7 for now. Tune the NMS limit and the confidence on **Split B validation only**, never on this clip.
- **Reason:** one clip without labels can't show whether a lower limit also removes real boats that are close together. Tuning on a demo clip would only make the demo look better.
- **Cost:** until then, some boats are counted twice.

## 2026-12-22: The web page is served from the folder on disk
- **Problem:** after `docker compose up --build -d`, the page was still the old one. Docker's build log shows that build started at 16:01:29. The new web files were saved at 16:01:48, so it packed the old ones. Nothing was rebuilt again until the `--no-cache` build at 16:11:50. We could not make Docker's cache serve an old page in five tries.
- **Decision:** the gateway reads `web/` straight from the folder, so an old copy inside an image no longer matters.
- **Cost:** the gateway needs the repo folder next to it. A copy is still baked into the image for use without the folder.

## 2026-12-22: Guesses about MODD's gt.mat, to check when the data arrives
We have not seen a real file. The brief only says that boxes are in `largeobjects` and `smallobjects`, as x1, y1, x2, y2.
- **Layout:** one entry per frame, at the top level or inside a struct. The parser stops and describes the file if it finds anything else.
- **Order:** entry 1 belongs to the first image when names are sorted by number. A different *count* stops the script. A shifted *order* does not: only looking at the 20 pictures can show it.
- **Pixels counted from 1, last pixel included** (MATLAB's habit). `results/data/summary.json` shows the smallest and largest values. If any are 0, use `--coordinates zero`.
- **Corners, not x, y, width, height.** The script stops if over 10% of boxes have the second corner before the first.
- **A frame with no entry means "no obstacle"**, not "not labelled".
- **Cost:** a wrong guess here would hurt every later number, so nothing is trained before the pictures are checked by eye.

## 2026-12-22: How we score and tune
- **mAP50** comes from pycocotools, on every row, with confidence 0.001. PyTorch and ONNX models go through the same letterbox, NMS and scoring, so only the model run differs.
- **NMS limit:** the best mAP50 on Split B validation. **Default confidence:** the best F1 there, which balances missed obstacles against false alarms.
- **Cost:** F1 treats a miss and a false alarm as equally bad. For a boat a miss is worse, so `tune.py` prints recall and false alarms for every confidence, and we may choose a lower one on purpose.
- **"Large" and "small"** follow MODD: crossing the water's edge, or fully below it. It is not about size in pixels.

## 2026-12-22: Training settings, before seeing any data
- YOLO11n, 640 px, 60 epochs, batch 16, AdamW at 0.002, seed 0, no early stop, left-right flip only. The same for A and B.
- **Reason:** starting values for a small pretrained model. The 2-epoch smoke test checks that a run fits in 1 hour.
- **Cost:** not tuned yet. Any change must be judged on Split B validation and then used for both.
