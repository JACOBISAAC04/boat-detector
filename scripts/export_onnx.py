"""Convert YOLO weights to ONNX and check that both give the same numbers.

Example: python scripts/export_onnx.py yolo11n.pt models/yolo11n_coco.onnx
"""

import argparse
import shutil

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

MAX_BOX_DIFFERENCE = 0.1  # pixels, on values up to several hundred
MAX_SCORE_DIFFERENCE = 0.001  # scores run from 0 to 1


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

    difference = np.abs(expected - actual)
    boxes, scores = difference[:, :4].max(), difference[:, 4:].max()  # the first 4 rows are the box, the rest are scores
    print(f"input {size}, output shape {actual.shape}, largest difference: boxes {boxes:.6f} px, scores {scores:.6f}")
    if not (boxes <= MAX_BOX_DIFFERENCE and scores <= MAX_SCORE_DIFFERENCE):  # written so that NaN also fails
        raise SystemExit("ONNX output does not match PyTorch")


if __name__ == "__main__":
    main()
