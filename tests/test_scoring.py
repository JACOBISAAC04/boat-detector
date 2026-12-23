from pathlib import Path

import numpy as np
import pytest

from scripts.common import Frame
from scripts.find_failures import drop_repeats, find
from scripts.scoring import counts_at, map50, match, mostly_above_water, size_group

NONE = np.zeros((0, 4)), np.zeros(0)


def frame(boxes, kinds=None, index=0):
    boxes = np.array(boxes, float).reshape(-1, 4)
    return Frame(str(index), "s", index, Path(), 640, 480, boxes, kinds or ["large"] * len(boxes))


def found(*pairs):
    return np.array([box for box, _ in pairs], float).reshape(-1, 4), np.array([score for _, score in pairs], float)


A, B = [0, 0, 100, 100], [200, 200, 300, 300]


def test_match_uses_each_real_box_once():
    boxes, scores = found((A, 0.6), (A, 0.9), (B, 0.5), ([500, 0, 600, 100], 0.8))
    assert match(boxes, scores, np.array([A, B], float)).tolist() == [-1, 0, 1, -1]
    assert match(*NONE, np.array([A], float)).tolist() == []
    assert match(boxes, scores, np.zeros((0, 4))).tolist() == [-1] * 4


def test_map50_known_answers():
    frames = [frame([A]), frame([B])]
    assert map50(frames, [found((A, 0.9)), found((B, 0.8))]) == pytest.approx(1)
    assert map50(frames, [NONE, NONE]) == 0
    assert map50([frame([])], [found((A, 0.9))]) is None
    # One of two found, no false alarms: precision is 1 up to recall 0.5, so 51 of 101 steps
    assert map50(frames, [found((A, 0.9)), NONE]) == pytest.approx(51 / 101)


def test_false_alarms_on_empty_frames_lower_map50():
    frames = [frame([A]), frame([])]
    # The false alarm scores higher than the real find, so precision is 1/2 everywhere
    assert map50(frames, [found((A, 0.5)), found((B, 0.9))]) == pytest.approx(0.5)


def test_map50_counts_the_first_annotation():
    # pycocotools ignores a match with annotation id 0, so our ids must start at 1
    assert map50([frame([A])], [found((A, 0.9))]) == pytest.approx(1)


def test_counts_split_large_and_small():
    frames = [frame([A, B], ["large", "small"]), frame([])]
    row = counts_at(frames, [found((A, 0.9), (B, 0.2)), found((B, 0.7))], confidence=0.5, input_size=640)
    assert (row["recall_large"], row["recall_small"], row["recall"]) == (1, 0, 0.5)
    assert row["false_alarms"] == 1 and row["false_alarms_per_frame"] == 0.5 and row["precision"] == 0.5


@pytest.mark.parametrize("side, scale, group", [
    (15, 0.5, "under 8 px"), (16, 0.5, "8-16 px"), (16, 1, "16-32 px"), (31.9, 1, "16-32 px"), (32, 1, "over 32 px"),
])
def test_size_groups_use_the_shrunk_box(side, scale, group):
    assert size_group(np.array([10, 10, 10 + side, 10 + side]), scale) == group


def test_recall_by_size():
    wide = Frame("0", "s", 0, Path(), 1280, 960, np.array([[0, 0, 10, 10], [100, 100, 200, 200]], float), ["large", "small"])
    row = counts_at([wide], [found(([100, 100, 200, 200], 0.9))], 0.5, input_size=640)  # everything is halved
    groups = row["by_size_at_input"]["groups"]
    assert groups["under 8 px"] == {"obstacles": 1, "found": 0, "recall": 0}
    assert groups["over 32 px"] == {"obstacles": 1, "found": 1, "recall": 1}
    assert groups["8-16 px"]["recall"] is None


def test_false_alarms_above_the_water_line_are_counted_apart():
    sea = frame([A])
    sea.edge = [[0, 200], [639, 200]]
    moored, low = [300, 50, 400, 210], [300, 190, 400, 400]  # 150 of 160 rows above the line, then 10 of 210
    assert mostly_above_water(np.array([moored, low], float), sea).tolist() == [True, False]
    row = counts_at([sea], [found((A, 0.9), (moored, 0.8), (low, 0.7))], 0.5, 640)
    assert (row["false_alarms"], row["false_alarms_above_water"], row["false_alarms_on_water"]) == (2, 1, 1)
    # MODD v1 has no such line, so we say "unknown" and not 0
    assert counts_at([frame([A])], [found((B, 0.9))], 0.5, 640)["false_alarms_above_water"] is None


def test_failure_hints():
    boxes, scores = found((A, 0.1), ([200, 200, 300, 240], 0.9))
    failures = find(frame([A, B, [400, 0, 420, 20]]), boxes, scores, confidence=0.25)
    assert [f["type"] for f in failures] == ["miss", "miss", "miss", "false_alarm"]
    assert "score 0.10 is under" in failures[0]["hint"]
    assert "overlaps only 0.40" in failures[1]["hint"]
    assert "nothing found" in failures[2]["hint"]


def test_same_failure_in_nearby_frames_is_listed_once():
    item = lambda index, rank, box: dict(sequence="s", index=index, rank=rank, box=box)
    kept = drop_repeats([item(0, 5, A), item(4, 9, A), item(4, 1, B), item(80, 2, A)], limit=10)
    assert [(f["index"], f["rank"]) for f in kept] == [(4, 9), (80, 2), (4, 1)]
