import numpy as np
import pytest

from detector.boxes import iou, iou_with_all, nms


def test_overlap():
    # Areas 800 and 900, sharing a region 10 wide and 20 tall
    assert iou((10, 20, 30, 60), (20, 40, 50, 70)) == pytest.approx(200 / 1500)


def test_identical():
    assert iou((10, 20, 30, 60), (10, 20, 30, 60)) == pytest.approx(1.0)


def test_touching_edges():
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def test_not_touching():
    # Apart in both x and y
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_zero_area_box():
    point = (5, 5, 5, 5)
    assert iou(point, (0, 0, 10, 10)) == 0.0
    assert iou(point, point) == 0.0


def test_fast_iou_agrees_with_simple_iou():
    corners = np.random.default_rng(0).integers(0, 50, (200, 2, 2))
    boxes = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)
    expected = [iou(boxes[0], other) for other in boxes]
    assert iou_with_all(boxes[0], boxes) == pytest.approx(expected)


def test_nms_drops_the_weaker_duplicate():
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [0, 0, 10, 9]])
    scores = np.array([0.6, 0.5, 0.9])
    # Boxes 0 and 2 overlap by 0.9, so only the better one (2) stays
    assert nms(boxes, scores, 0.7).tolist() == [2, 1]
    # With a looser limit all three stay, best first
    assert nms(boxes, scores, 0.95).tolist() == [2, 0, 1]


def test_nms_with_no_boxes():
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.7).tolist() == []
