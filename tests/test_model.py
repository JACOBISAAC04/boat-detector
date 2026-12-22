import numpy as np
import pytest

from detector.draw import draw_boxes
from detector.model import Detector, decode, prepare
from service.app import SETTINGS

CLASS_ID = SETTINGS["class_ids"][0]


@pytest.fixture(scope="module")
def detector():
    return Detector(f"models/{SETTINGS['file']}", SETTINGS["class_ids"])


def test_prepare_swaps_blue_and_red_and_scales_to_one():
    blue = np.zeros((4, 4, 3), np.uint8)
    blue[:, :, 0] = 255  # OpenCV keeps blue first
    result = prepare(blue)
    assert result.shape == (1, 3, 4, 4) and result.dtype == np.float32
    assert result[0, :, 0, 0].tolist() == [0, 0, 1]  # the model wants red, green, blue


def test_decode_filters_by_class_and_confidence():
    # Two classes, three candidates: centre x, centre y, width, height, score 0, score 1
    candidates = np.array(
        [[100, 100, 20, 40, 0.1, 0.9], [200, 200, 10, 10, 0.9, 0.1], [300, 300, 10, 10, 0, 0.5]]
    )
    boxes, scores = decode(candidates.T, 0.5, class_ids=[1])
    assert boxes.tolist() == [[90, 80, 110, 120], [295, 295, 305, 305]]
    assert scores.tolist() == [0.9, 0.5]


def test_boxes_come_back_in_original_pixels(monkeypatch, detector):
    # Pretend the model saw one boat, twice, in the square made from a 1280 x 720 photo
    output = np.zeros((1, 4 + max(SETTINGS["class_ids"]) + 1, 8400), np.float32)
    output[0, :4, 0] = [200, 300, 200, 200]
    output[0, :4, 1] = [201, 300, 200, 200]
    output[0, 4 + CLASS_ID, :2] = [0.8, 0.6]

    class FakeSession:
        def run(self, *_):
            return [output]

    monkeypatch.setattr(detector, "session", FakeSession())
    boxes, scores = detector.detect(np.zeros((720, 1280, 3), np.uint8))
    assert boxes.tolist() == [[200, 120, 600, 520]]
    assert scores == pytest.approx([0.8])


def test_nothing_found_gives_empty_lists(detector):
    boxes, scores = detector.detect(np.full((480, 640, 3), 128, np.uint8), confidence=1.0)
    assert boxes.shape == (0, 4) and scores.shape == (0,)


def test_drawing_leaves_the_original_alone():
    image = np.zeros((100, 100, 3), np.uint8)
    result = draw_boxes(image, np.array([[10, 0, 60, 70]]), np.array([0.87]))
    assert image.sum() == 0
    assert result.shape == image.shape and result.sum() > 0
