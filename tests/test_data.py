import json
import sys

import numpy as np
import pytest
from scipy.io import savemat

from scripts import make_splits, prepare_data
from scripts.common import ROOT, load_frames, load_split, safe_output
from scripts.ground_truth import UnknownLayout, read_ground_truth
from scripts.prepare_data import clean_boxes, yolo_lines
from tests.fake_modd import cell, make

ONE, TWO = [[1, 2, 3, 4]], [[1, 2, 3, 4], [5, 6, 7, 8]]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A small prepared fake dataset."""
    folder = tmp_path_factory.mktemp("fake")
    make(folder / "modd", sequences=6, frames=30)
    run(prepare_data, "--data", folder / "modd", "--results", folder / "results", "--checks", folder / "checks")
    return folder


def run(script, *arguments):
    before, sys.argv = sys.argv, ["script", *map(str, arguments)]
    try:
        script.main()
    finally:
        sys.argv = before


def struct_per_frame(large, small):
    result = np.empty((1, len(large)), dtype=[("largeobjects", object), ("smallobjects", object)])
    for i, (a, b) in enumerate(zip(large, small)):
        result[0, i] = np.array(a, float), np.array(b, float)
    return result


# ---------- Reading gt.mat ----------

@pytest.mark.parametrize("contents", [
    {"largeobjects": cell([[], ONE, TWO]), "smallobjects": cell([ONE, [], []])},
    {"largeobjects": cell([[], ONE, TWO]).T, "smallobjects": cell([ONE, [], []]).T},
    {"gt": {"largeobjects": cell([[], ONE, TWO]), "smallobjects": cell([ONE, [], []])}},
    {"gt": struct_per_frame([[], ONE, TWO], [ONE, [], []])},
], ids=["row of cells", "column of cells", "inside one struct", "one struct per frame"])
def test_likely_layouts_all_read_the_same(tmp_path, contents):
    savemat(tmp_path / "gt.mat", contents)
    truth = read_ground_truth(tmp_path / "gt.mat")
    assert [boxes.tolist() for boxes in truth["large"]] == [[], ONE, TWO]
    assert [boxes.tolist() for boxes in truth["small"]] == [ONE, [], []]


def test_single_box_stored_as_a_column(tmp_path):
    column = np.empty((1, 1), dtype=object)
    column[0, 0] = np.array([[1.0], [2], [3], [4]])
    savemat(tmp_path / "gt.mat", {"largeobjects": column, "smallobjects": cell([[]])})
    assert read_ground_truth(tmp_path / "gt.mat")["large"][0].tolist() == ONE


@pytest.mark.parametrize("contents, words", [
    ({"boxes": np.ones((3, 4))}, "no 'largeobjects' found"),
    ({"largeobjects": np.ones((3, 5)), "smallobjects": np.ones((3, 5))}, "not a list with one entry per frame"),
    ({"largeobjects": cell([ONE, ONE]), "smallobjects": cell([ONE])}, "different lengths"),
])
def test_unknown_layouts_stop_with_a_description(tmp_path, contents, words):
    savemat(tmp_path / "gt.mat", contents)
    with pytest.raises(UnknownLayout, match=words) as error:
        read_ground_truth(tmp_path / "gt.mat")
    assert "shape" in str(error.value)


def test_labels_that_do_not_match_the_images_stop_everything(tmp_path):
    make(tmp_path / "modd", sequences=1, frames=5)
    (tmp_path / "modd" / "01" / "images" / "00003.jpg").unlink()
    with pytest.raises(UnknownLayout, match="4 images but 5 label entries"):
        run(prepare_data, "--data", tmp_path / "modd", "--results", tmp_path, "--checks", tmp_path)


# ---------- Cleaning boxes ----------

@pytest.mark.parametrize("raw, expected, problem", [
    ([1, 1, 640, 480], [[0, 0, 640, 480]], None),  # MATLAB's way of saying "the whole image"
    ([600, 100, 700, 200], [[599, 99, 640, 200]], "clipped"),
    ([700, 100, 800, 200], [], "dropped"),
    ([200, 150, 100, 100], [[100, 100, 199, 149]], "fixed"),
    ([50, 51, 50, 50], [], "dropped"),
    ([float("nan"), 1, 2, 3], [], "dropped"),
])
def test_clean_boxes(raw, expected, problem):
    boxes, kinds, problems = clean_boxes(np.array([raw], float), ["large"], 640, 480, matlab=True)
    assert boxes.tolist() == expected and len(kinds) == len(expected)
    assert (problem in problems[0][0]) if problem else (problems == [])


def test_yolo_format():
    # 64 wide and 48 tall, with its centre at (320, 240)
    assert yolo_lines(np.array([[288, 216, 352, 264]]), 640, 480) == "0 0.500000 0.500000 0.100000 0.100000\n"
    assert yolo_lines(np.zeros((0, 4)), 640, 480) == ""


def test_prepared_dataset(data):
    frames = load_frames(data / "modd")
    assert len(frames) == 180
    frame = frames["02/images/00001.jpg"]
    assert (frame.sequence, frame.index, frame.kinds) == ("02", 0, ["large", "small"])
    label = data / "modd" / "02" / "labels" / "00001.txt"
    assert len(label.read_text().splitlines()) == 2
    assert (data / "modd" / "02" / "labels" / "00005.txt").read_text() == ""  # an empty frame
    problems = json.loads((data / "results" / "summary.json").read_text())["problems"]
    assert sum(problems.values()) == 6
    assert len(list((data / "checks").glob("random_??.jpg"))) == 20
    assert (data / "checks" / "overview.jpg").exists() and (data / "checks" / "contact_sheet.jpg").exists()


# ---------- Splits ----------

@pytest.fixture(scope="module")
def splits(data):
    config = {"approved": True, "reason": "test", "train": ["01", "02", "03", "04"], "val": ["05"], "test": ["06"]}
    folder = data / "splits"
    folder.mkdir()
    (folder / "split_b_config.json").write_text(json.dumps(config))
    run(make_splits, "--data", data / "modd", "--splits", folder)
    frames = load_frames(data / "modd")
    return {
        name: {part: load_split(folder / name / f"{part}.txt", frames) for part in make_splits.PARTS}
        for name in ("split_a", "split_b")
    }


def test_split_b_keeps_sequences_apart(splits):
    parts = [{frame.sequence for frame in splits["split_b"][part]} for part in make_splits.PARTS]
    assert parts == [{"01", "02", "03", "04"}, {"05"}, {"06"}]


def test_both_splits_share_a_pool_and_sizes(splits):
    sizes = {name: [len(split[part]) for part in make_splits.PARTS] for name, split in splits.items()}
    assert sizes["split_a"] == sizes["split_b"] == [32, 8, 8]
    pools = [[frame.id for part in split.values() for frame in part] for split in splits.values()]
    assert len(set(pools[0])) == len(pools[0]) and set(pools[0]) == set(pools[1])
    assert all(frame.index % 4 == 0 for part in splits["split_a"].values() for frame in part)


@pytest.mark.parametrize("folder", [ROOT / "splits" / "split_b", ROOT / "splits" / "modd2" / "split_b"], ids=["MODD", "MODD2"])
def test_committed_split_b_does_not_leak(folder):
    """Checks the real lists, once they exist."""
    if not folder.exists():
        pytest.skip("the real splits have not been made yet")
    parts = [{line.split("/images/")[0] for line in (folder / f"{part}.txt").read_text().split()} for part in make_splits.PARTS]
    assert all(parts) and not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


def test_splits_do_not_change_once_made(data, splits):
    with pytest.raises(SystemExit, match="already exist"):
        run(make_splits, "--data", data / "modd", "--splits", data / "splits")


@pytest.mark.parametrize("change, words", [
    ({"approved": False}, "not approved"),
    ({"reason": " "}, "not approved"),
    ({"test": ["05", "06"]}, "more than one part"),
    ({"test": []}, "Not placed"),
])
def test_bad_split_b_configs_are_refused(data, change, words):
    good = {"approved": True, "reason": "test", "train": ["01", "02", "03", "04"], "val": ["05"], "test": ["06"]}
    with pytest.raises(SystemExit, match=words):
        make_splits.split_b(list(load_frames(data / "modd").values()), {**good, **change})


def test_fake_data_can_not_reach_the_results_folder(data, tmp_path):
    for place in ("results", "splits", "models/model.json", "README.md"):
        with pytest.raises(SystemExit, match="fake data"):
            safe_output(ROOT / place, data / "modd")
    assert safe_output(tmp_path, data / "modd") == tmp_path.resolve()
    assert safe_output(ROOT / "results", tmp_path) == ROOT / "results"  # real data may go there
