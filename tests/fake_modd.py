"""Make a tiny made-up dataset in the folder layout the brief describes for MODD.

    python -m tests.fake_modd <empty folder outside the repo>

It only checks that the scripts run. Its numbers mean nothing.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.io import savemat

from scripts.common import FAKE_MARK

WIDTH, HEIGHT, HORIZON = 640, 480, 200


def cell(entries: list) -> np.ndarray:
    """A MATLAB cell array: a list whose entries can have different shapes."""
    result = np.empty((1, len(entries)), dtype=object)
    for number, entry in enumerate(entries):
        result[0, number] = np.array(entry, dtype=float).reshape(-1, 4) if len(entry) else np.zeros((0, 0))
    return result


def draw_frame(sequence: int, index: int, boat: np.ndarray, noise: np.random.Generator):
    """Return one picture with its large and small boxes, counted from 1 as MATLAB does."""
    image = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    image[:HORIZON] = (200 - 8 * sequence, 170, 120 + 8 * sequence)
    image[HORIZON:] = (110, 80 + 6 * sequence, 50)
    image = np.clip(image + noise.normal(0, 6, image.shape), 0, 255).astype(np.uint8)
    large, small = [], []
    if index % 5 != 4:  # every fifth frame is empty
        width = 90 + 12 * (sequence % 5)
        height = width * boat.shape[0] // boat.shape[1]
        x, y = 20 + 30 * sequence % 300 + 3 * index, HORIZON - height * 2 // 3
        image[y : y + height, x : x + width] = cv2.resize(boat, (width, height))
        large.append([x + 1, y + 1, x + width, y + height])
        if index % 3 == 0:
            cx, cy, r = 500 - 4 * index, 300 + 8 * (sequence % 6), 9
            cv2.circle(image, (cx, cy), r, (0, 90, 255), -1)
            small.append([cx - r + 1, cy - r + 1, cx + r + 1, cy + r + 1])
    return image, large, small


def make(folder: Path, sequences: int = 12, frames: int = 40) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / FAKE_MARK).write_text("made by tests/fake_modd.py\n")
    photo = cv2.imread(str(Path(__file__).parent.parent / "samples" / "fishing_boat.jpg"))
    boat = photo[340:770, 430:1110]
    noise = np.random.default_rng(0)
    for number in range(1, sequences + 1):
        images = folder / f"{number:02d}" / "images"
        images.mkdir(parents=True)
        large, small = [], []
        for index in range(frames):
            image, large_boxes, small_boxes = draw_frame(number, index, boat, noise)
            cv2.imwrite(str(images / f"{index + 1:05d}.jpg"), image)
            large.append(large_boxes)
            small.append(small_boxes)
        if number == 1 and frames >= 30:  # one of each kind of bad box, on frames that are otherwise empty
            large[4] = [[600, 100, 700, 200]]  # partly outside
            large[9] = [[700, 100, 800, 200]]  # fully outside
            large[14] = [[200, 150, 100, 100]]  # corners swapped
            large[19] = [[50, 51, 50, 50]]  # no height
            large[24] = [[np.nan, 1, 2, 3]]
            large[29] = [[10, 10, 50, 50], [10, 10, 50, 50]]  # twice
        savemat(folder / f"{number:02d}" / "gt.mat", {"largeobjects": cell(large), "smallobjects": cell(small)})


if __name__ == "__main__":
    make(Path(sys.argv[1]))
