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
