"""Fit an image into the model's square input, and map boxes back again."""

import cv2
import numpy as np

PAD_COLOUR = (114, 114, 114)  # the grey YOLO models are trained with


def letterbox(image: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    """Resize without stretching, then pad to a square.

    Returns the square image, the scale used, and the left and top padding.
    """
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    left = (size - new_width) // 2
    top = (size - new_height) // 2
    right = size - new_width - left
    bottom = size - new_height - top
    square = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_COLOUR
    )
    return square, scale, left, top


def undo_letterbox(
    boxes: np.ndarray, scale: float, left: int, top: int, width: int, height: int
) -> np.ndarray:
    """Map N x 4 boxes from the square back to pixels in the width x height original."""
    original = (boxes - [left, top, left, top]) / scale
    return original.clip(0, [width, height, width, height])
