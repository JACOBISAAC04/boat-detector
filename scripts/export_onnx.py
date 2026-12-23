"""Convert YOLO weights to ONNX and check that both give the same numbers.

Example: python scripts/export_onnx.py yolo11n.pt models/yolo11n_coco.onnx
"""

import argparse
import shutil

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

MAX_DIFFERENCE = 0.01  # box values are in pixels, scores run from 0 to 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="trained .pt file")
    parser.add_argument("output", help="where to write the .onnx file")
    args = parser.parse_args()

    size = YOLO(args.weights).overrides["imgsz"]  # the size it was trained at
    exported = YOLO(args.weights).export(format="onnx", imgsz=size, nms=False, device="cpu")
    shutil.move(exported, args.output)

    # Give both versions the same random image and compare the raw outputs
    image = np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32)
    with torch.no_grad():
        expected = YOLO(args.weights).model.float().eval()(torch.from_numpy(image))[0].numpy()
    session = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    actual = session.run(None, {session.get_inputs()[0].name: image})[0]

    difference = np.abs(expected - actual).max()
    print(f"input {size}, output shape {actual.shape}, largest difference {difference:.6f}")
    if difference > MAX_DIFFERENCE:
        raise SystemExit("ONNX output does not match PyTorch")


if __name__ == "__main__":
    main()
