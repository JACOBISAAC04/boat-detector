"""Box geometry shared by evaluation and the service."""

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def iou(a: Box, b: Box) -> float:
    """Return intersection over union of two boxes, from 0.0 to 1.0."""
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])

    # Boxes that don't meet give a negative width or height, so stop at 0
    intersection = max(0, right - left) * max(0, bottom - top)

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection

    if union <= 0:  # both boxes have no area
        return 0.0
    return intersection / union


def iou_with_all(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Same sum as iou, but compares one box with N boxes at once, which is much faster."""
    left_top = np.maximum(box[:2], boxes[:, :2])
    right_bottom = np.minimum(box[2:], boxes[:, 2:])
    intersection = (right_bottom - left_top).clip(0).prod(axis=1)

    area = (box[2:] - box[:2]).prod()
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    union = area + areas - intersection
    return np.divide(intersection, union, out=np.zeros(len(boxes)), where=union > 0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Return the indexes of the boxes to keep, best score first.

    Any box that overlaps a better one by more than iou_threshold is dropped.
    """
    remaining = np.argsort(-scores, kind="stable")
    keep = []
    while len(remaining) > 0:
        best, others = remaining[0], remaining[1:]
        keep.append(best)
        overlaps = iou_with_all(boxes[best], boxes[others])
        remaining = others[overlaps <= iou_threshold]
    return np.array(keep, dtype=int)
