"""The scoring rules, in one place, so every row of the table is measured the same way."""

import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detector.boxes import iou_with_all
from scripts.common import Frame

MATCH_IOU = 0.5
Detections = list[tuple[np.ndarray, np.ndarray]]  # (boxes, scores) for each frame


def match(boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """For each detection, the index of the real box it found, or -1 for a false alarm.

    The best score chooses first, and each real box can be found only once.
    """
    found = np.full(len(boxes), -1)
    free = np.ones(len(truth), dtype=bool)
    for number in np.argsort(-scores, kind="stable"):
        if not free.any():
            break
        overlaps = np.where(free, iou_with_all(boxes[number], truth), 0)
        best = overlaps.argmax()
        if overlaps[best] >= MATCH_IOU:
            found[number] = best
            free[best] = False
    return found


def map50(frames: list[Frame], detections: Detections) -> float | None:
    """mAP50 from pycocotools. None when there is nothing to find."""
    annotations, results = [], []
    for image_id, (frame, (boxes, scores)) in enumerate(zip(frames, detections, strict=True), 1):
        for box in frame.boxes:
            size = box[2:] - box[:2]
            annotations.append({
                "id": len(annotations) + 1,  # pycocotools treats id 0 as "no match"
                "image_id": image_id, "category_id": 1, "iscrowd": 0,
                "bbox": [*box[:2], *size], "area": float(size.prod()),
            })
        for box, score in zip(boxes, scores):
            results.append({"image_id": image_id, "category_id": 1, "bbox": [*box[:2], *(box[2:] - box[:2])], "score": float(score)})
    if not annotations:
        return None
    if not results:
        return 0.0

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints a lot
        truth = COCO()
        truth.dataset = {
            "images": [{"id": number} for number in range(1, len(frames) + 1)],
            "annotations": annotations, "categories": [{"id": 1, "name": "obstacle"}],
        }
        truth.createIndex()
        scorer = COCOeval(truth, truth.loadRes(results), "bbox")
        scorer.params.iouThrs = np.array([MATCH_IOU])
        scorer.evaluate()
        scorer.accumulate()
    # Axes: IoU limit, recall step, class, object size (0 = all), boxes per image (last = 100)
    return float(scorer.eval["precision"][0, :, 0, 0, -1].mean())


def counts_at(frames: list[Frame], detections: Detections, confidence: float) -> dict:
    """What a user would see at one confidence: obstacles found, and false alarms."""
    total = {"large": 0, "small": 0}
    hit = {"large": 0, "small": 0}
    false_alarms = 0
    for frame, (boxes, scores) in zip(frames, detections, strict=True):
        good = scores >= confidence
        found = match(boxes[good], scores[good], frame.boxes)
        false_alarms += int((found == -1).sum())
        for number, kind in enumerate(frame.kinds):
            total[kind] += 1
            hit[kind] += int(number in found)
    hits, obstacles = sum(hit.values()), sum(total.values())
    share = lambda part, whole: part / whole if whole else None
    return {
        "confidence": confidence,
        "recall": share(hits, obstacles),
        "recall_large": share(hit["large"], total["large"]),
        "recall_small": share(hit["small"], total["small"]),
        "precision": share(hits, hits + false_alarms),
        "obstacles": obstacles, "large": total["large"], "small": total["small"],
        "found": hits, "false_alarms": false_alarms,
        "false_alarms_per_frame": false_alarms / len(frames),
    }
