# Decisions

Each entry: the decision, the reason, and what it costs.

## 2026-12-22: Train on Google Colab, run everything else locally
- **Reason:** `nvidia-smi` is not available on the laptop (Intel Core Ultra 7 155H), so there is no usable NVIDIA GPU.
- **Cost:** Colab sessions can disconnect, so checkpoints must go to Google Drive, and the data must be downloaded there again.

## 2026-12-22: Build the export and product before the data arrives
- **Reason:** the MODD server is down from two networks. Letterbox, `detector/` and the service don't need the dataset, so stock COCO YOLO11n stands in for our model.
- **Cost:** we build before looking at the data, so some choices may need redoing, and the model must be swapped and the parity test rerun later. Copies from other sources were ruled out because we can't confirm they match the original.
