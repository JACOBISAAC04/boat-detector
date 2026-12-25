from pathlib import Path

import numpy as np

from scripts.common import Frame
from scripts.scaling import TILE, detect_tiles, every_second, starts


def test_tiles_cover_a_full_hd_frame_with_enough_overlap():
    for length, number in ((1920, 4), (1080, 2)):
        edges = starts(length)
        assert len(edges) == number and edges[0] == 0 and edges[-1] == length - TILE
        assert max(np.diff(edges)) <= TILE * 0.85  # neighbours share at least 15%


def test_one_object_in_two_tiles_becomes_one_box_in_frame_pixels():
    class FindsWhite:
        def detect(self, tile, confidence, limit):
            rows, columns = np.nonzero(tile[:, :, 0])
            if not len(rows):
                return np.zeros((0, 4)), np.zeros(0)
            return np.array([[columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]], float), np.array([0.9])

    image = np.zeros((1080, 1920, 3), np.uint8)
    image[500:540, 450:500] = 255  # inside four tiles
    boxes, _ = detect_tiles(FindsWhite(), image, 0.1, 0.3)
    assert boxes.tolist() == [[450, 500, 500, 540]]


def test_skipped_frames_show_the_boxes_before_them_but_never_from_another_sequence():
    def frame(sequence, x):
        return Frame(f"{sequence}{x}", sequence, 0, Path(), 640, 480, np.array([[x, 0, x + 10, 10]], float), ["large"])

    frames = [frame("a", 0), frame("a", 100), frame("a", 100), frame("b", 200), frame("b", 200), frame("b", 200)]
    found = [(f.boxes, np.array([0.9])) for f in frames]  # a perfect detector
    row = every_second(frames, found, 0.1)["start 0"]
    assert row["frames_with_reused_boxes"] == 2
    assert (row["found"], row["missed"], row["false_alarms"]) == (5, 1, 1)  # only a's second frame moved
