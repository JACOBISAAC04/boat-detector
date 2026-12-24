import json

import pytest

from scripts.coco_boats import LISTS, pick
from scripts.general_check import verdict


def box(image, category=9, crowd=0, size=10):
    return {"image_id": image, "category_id": category, "iscrowd": crowd, "bbox": [1, 2, size, size]}


def coco(annotations):
    images = [{"id": n, "file_name": f"{n}.jpg", "width": 64, "height": 48} for n in range(10)]
    return {"categories": [{"id": 9, "name": "boat"}, {"id": 1, "name": "person"}], "images": images, "annotations": annotations}


def test_only_single_boats_are_kept():
    # Photo 0: a boat, a person and a group of boats. Photo 1: a person. Photo 2: only a group. Photo 3: an empty box
    photos, facts = pick(coco([box(0), box(0, 1), box(0, crowd=1), box(1, 1), box(2, crowd=1), box(3, size=0)]), 5)
    assert photos == [{"file": "0.jpg", "width": 64, "height": 48, "boxes": [[1, 2, 11, 12]]}]
    assert facts == {"photos_with_boats": 1, "photos": 1, "boats": 1, "group_boxes_left_out": 1}


def test_the_same_photos_every_time():
    contents = coco([box(n) for n in range(10)])
    first, second = pick(contents, 4)[0], pick(contents, 4)[0]
    assert first == second and len({photo["file"] for photo in first}) == 4


def test_committed_lists():
    lists = {part: json.loads((LISTS / f"{part}.json").read_text()) for part in ("train", "val")}
    assert lists["train"]["photos"] == len(lists["train"]["list"]) == 1000
    assert lists["val"]["photos"] == len(lists["val"]["list"])
    names = {part: {photo["file"] for photo in content["list"]} for part, content in lists.items()}
    assert len(names["train"]) == 1000 and not names["train"] & names["val"]
    for photo in lists["train"]["list"] + lists["val"]["list"]:
        assert photo["boxes"]
        for x1, y1, x2, y2 in photo["boxes"]:
            assert 0 <= x1 < x2 <= photo["width"] + 0.02 and 0 <= y1 < y2 <= photo["height"] + 0.02


@pytest.mark.parametrize("recall, kope82, use", [(0.4, 0.72, "new"), (0.4, 0.70, "old"), (0.15, 0.80, "old")])
def test_the_rule(recall, kope82, use):
    old = {"coco": {"recall": 0.1}, "kope82": {"map50": 0.735}}
    assert verdict(old, {"coco": {"recall": recall}, "kope82": {"map50": kope82}})["use"] == use
