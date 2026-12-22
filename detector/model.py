"""Run the ONNX model on one image. Evaluation and the service both use this file."""

from collections.abc import Sequence

import cv2
import numpy as np
import onnxruntime as ort

from detector.boxes import nms
from detector.letterbox import letterbox, undo_letterbox

COCO_BOAT = 8  # the position of 'boat' in COCO's list of 80 classes
MAX_BOXES = 300


def prepare(square: np.ndarray) -> np.ndarray:
    """Turn an OpenCV image into the numbers the model expects."""
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
    channels_first = rgb.transpose(2, 0, 1)
    return channels_first[np.newaxis].astype(np.float32) / 255


def decode(
    output: np.ndarray, confidence: float, class_ids: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the candidates that score at least `confidence` for any wanted class.

    Input is (4 + classes, candidates). Returns N x 4 corner boxes and N scores.
    """
    candidates = output.T
    scores = candidates[:, 4:][:, list(class_ids)].max(axis=1)
    good = scores >= confidence
    centre, size = candidates[good, :2], candidates[good, 2:4]
    boxes = np.concatenate([centre - size / 2, centre + size / 2], axis=1)
    return boxes, scores[good]


class Detector:
    def __init__(self, model_path: str, class_ids: Sequence[int] = (0,), threads: int = 0):
        """class_ids: which model classes count as obstacles. threads: 0 lets ONNX Runtime choose."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            model_path, options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]
        self.class_ids = class_ids

    def detect(
        self, image: np.ndarray, confidence: float = 0.25, iou_threshold: float = 0.7
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find obstacles in a BGR image.

        Returns N x 4 boxes (x1, y1, x2, y2 in the image's own pixels) and N scores, best first.
        """
        return self.finish(self.propose(image, confidence), iou_threshold)

    def propose(self, image: np.ndarray, confidence: float) -> tuple:
        """Everything up to NMS: the boxes still sit in the square and may repeat."""
        height, width = image.shape[:2]
        square, scale, left, top = letterbox(image, self.size)
        boxes, scores = decode(self.run(prepare(square)), confidence, self.class_ids)
        return boxes, scores, (scale, left, top, width, height)

    def run(self, numbers: np.ndarray) -> np.ndarray:
        """The model itself: (1, 3, size, size) in, (4 + classes, candidates) out."""
        return self.session.run(None, {self.input_name: numbers})[0][0]

    def finish(self, proposal: tuple, iou_threshold: float) -> tuple[np.ndarray, np.ndarray]:
        """Remove duplicates, then map the boxes back to the original image."""
        boxes, scores, placement = proposal
        keep = nms(boxes, scores, iou_threshold)[:MAX_BOXES]
        return undo_letterbox(boxes[keep], *placement), scores[keep]
