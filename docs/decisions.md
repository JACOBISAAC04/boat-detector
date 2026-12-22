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
