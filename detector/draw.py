"""Draw detections on a copy of an image."""

import cv2
import numpy as np

ORANGE = (0, 140, 255)  # OpenCV colours are blue, green, red
BLACK = (0, 0, 0)


def draw_boxes(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Return a copy of the image with each box and its score drawn on it."""
    result = image.copy()
    height, width = image.shape[:2]
    thickness = max(2, round(max(height, width) / 400))
    font, font_size = cv2.FONT_HERSHEY_SIMPLEX, thickness / 4

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = (round(float(value)) for value in box)
        cv2.rectangle(result, (x1, y1), (x2, y2), ORANGE, thickness)

        label = f"{score:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(label, font, font_size, 1)
        label_top = max(0, y1 - text_height - 6)  # stay inside the image
        label_bottom = label_top + text_height + 6
        cv2.rectangle(result, (x1, label_top), (x1 + text_width + 4, label_bottom), ORANGE, -1)
        cv2.putText(result, label, (x1 + 2, label_bottom - 3), font, font_size, BLACK, 1, cv2.LINE_AA)
    return result
