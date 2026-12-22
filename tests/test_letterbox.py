import numpy as np
import pytest

from detector.letterbox import letterbox, undo_letterbox


@pytest.mark.parametrize("width, height", [(640, 480), (1920, 1080), (480, 640), (333, 517)])
def test_round_trip(width, height):
    # Draw a white rectangle on black, letterbox it, find it, and map it back
    box = [width // 4, height // 3, width // 2, height // 2]
    image = np.zeros((height, width, 3), np.uint8)
    image[box[1] : box[3], box[0] : box[2]] = 255

    square, scale, left, top = letterbox(image)
    assert square.shape == (640, 640, 3)

    ys, xs = np.where(square[:, :, 0] > 127)
    found = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]])
    result = undo_letterbox(found, scale, left, top, width, height)

    one_model_pixel = max(1, 1 / scale)
    assert result[0] == pytest.approx(box, abs=one_model_pixel)


def test_padding_of_a_640x480_frame():
    square, scale, left, top = letterbox(np.zeros((480, 640, 3), np.uint8))
    assert (scale, left, top) == (1.0, 0, 80)
    assert (square[:80] == 114).all() and (square[560:] == 114).all()
    assert (square[80:560] == 0).all()


def test_boxes_are_kept_inside_the_image():
    boxes = np.array([[-20, 0, 700, 640]])
    result = undo_letterbox(boxes, 1.0, 0, 80, 640, 480)
    assert result.tolist() == [[0, 0, 640, 480]]


def test_no_boxes():
    assert undo_letterbox(np.zeros((0, 4)), 1.0, 0, 80, 640, 480).shape == (0, 4)
