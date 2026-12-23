"""The scoring rules, in one place, so every row of the table is measured the same way."""

import contextlib
import io
from collections import Counter

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detector.boxes import iou_with_all
from scripts.common import Frame
from scripts.ground_truth import above_water

MATCH_IOU = 0.5
SIZE_GROUPS = {"under 8 px": 8, "8-16 px": 16, "16-32 px": 32, "over 32 px": float("inf")}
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


def size_group(box: np.ndarray, scale: float) -> str:
    """The box's size in pixels after the frame is shrunk to the model's input: the side of an equal square."""
    side = float(np.sqrt((box[2:] - box[:2]).prod())) * scale
    return next(name for name, limit in SIZE_GROUPS.items() if side < limit)


def mostly_above_water(boxes: np.ndarray, frame: Frame) -> np.ndarray:
    """True for boxes with more than half their area above the drawn water line."""
    if frame.edge is None or not len(boxes):
        return np.zeros(len(boxes), dtype=bool)
    mask = above_water(np.array(frame.edge), frame.width, frame.height)
    result = []
    for x1, y1, x2, y2 in boxes.round().astype(int):
        x1, y1 = min(x1, frame.width - 1), min(y1, frame.height - 1)
        result.append(mask[y1 : max(y2, y1 + 1), x1 : max(x2, x1 + 1)].mean() > 0.5)
    return np.array(result)


def counts_at(frames: list[Frame], detections: Detections, confidence: float, input_size: int) -> dict:
    """What a user would see at one confidence: obstacles found, and false alarms.

    input_size is only used to sort the obstacles into size groups.
    """
    total, hit = Counter(), Counter()
    false_alarms = above = 0
    for frame, (boxes, scores) in zip(frames, detections, strict=True):
        good = scores >= confidence
        found = match(boxes[good], scores[good], frame.boxes)
        wrong = boxes[good][found == -1]
        false_alarms += len(wrong)
        above += int(mostly_above_water(wrong, frame).sum())
        scale = input_size / max(frame.width, frame.height)
        for number, (box, kind) in enumerate(zip(frame.boxes, frame.kinds)):
            for group in ("all", kind, size_group(box, scale)):
                total[group] += 1
                hit[group] += int(number in found)
    share = lambda part, whole: part / whole if whole else None
    has_edge = any(frame.edge is not None for frame in frames)
    return {
        "confidence": confidence,
        "recall": share(hit["all"], total["all"]),
        "recall_large": share(hit["large"], total["large"]),
        "recall_small": share(hit["small"], total["small"]),
        "by_size_at_input": {"input_size": input_size, "groups": {
            name: {"obstacles": total[name], "found": hit[name], "recall": share(hit[name], total[name])} for name in SIZE_GROUPS
        }},
        "precision": share(hit["all"], hit["all"] + false_alarms),
        "obstacles": total["all"], "large": total["large"], "small": total["small"],
        "found": hit["all"], "false_alarms": false_alarms,
        "false_alarms_above_water": above if has_edge else None,
        "false_alarms_on_water": false_alarms - above if has_edge else None,
        "false_alarms_per_frame": false_alarms / len(frames),
    }
