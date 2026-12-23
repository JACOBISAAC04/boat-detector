"""A tiny made-up dataset in MODD2's real folder and label layout. Its numbers mean nothing."""

from pathlib import Path

import cv2
import numpy as np
from scipy.io import savemat

from scripts.common import FAKE_MARK

WIDTH, HEIGHT = 1278, 958
DAYS = ("kope01", "kope02", "kope03")


def save_label(path: Path, obstacles, edge) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(path, {"annotations": {"sea_edge": np.array(edge, float), "obstacles": np.array(obstacles, float).reshape(-1, 4)}})


def make2(folder: Path, frames: int = 5) -> None:
    """Two sequences for each day, holding only every 4th frame, as fetch_modd2 leaves them."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / FAKE_MARK).write_text("made by tests/fake_modd2.py\n")
    for day in DAYS:
        for first in (100, 900):
            sequence = folder / f"{day}-00-{first:08d}-{first + 4 * frames - 1:08d}"
            (sequence / "images").mkdir(parents=True)
            for number in range(first, first + 4 * frames, 4):
                name = f"{number:08d}L"
                cv2.imwrite(str(sequence / "images" / f"{name}.jpg"), np.full((HEIGHT, WIDTH, 3), number % 255, np.uint8))
                boxes = [] if number == first else [[100, 450, 80, 100], [600, 700, 20, 10]]
                save_label(sequence / "ground_truth" / f"{name}.mat", boxes, [[1, 500], [1278, 500]])
