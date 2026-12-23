import json
import zipfile

import numpy as np
import pytest

from scripts import make_splits, pack_data, prepare_data
from scripts.common import ROOT, dataset_name, home, load_frames
from scripts.ground_truth import UnknownLayout, read_modd2_frame
from tests.fake_modd2 import HEIGHT, WIDTH, make2, save_label
from tests.test_data import run

FLAT = [[1, 500], [1278, 500]]  # a level water line at row 500


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fake2")
    make2(folder / "modd2")
    run(prepare_data, "--data", folder / "modd2", "--results", folder / "results", "--checks", folder / "checks")
    return folder


def read(tmp_path, obstacles, edge=FLAT):
    save_label(tmp_path / "x.mat", obstacles, edge)
    return read_modd2_frame(tmp_path / "x.mat", WIDTH, HEIGHT)


@pytest.mark.parametrize("box, kind", [
    ([100, 450, 80, 100], "large"),  # rows 450 to 550: crosses the line
    ([100, 400, 80, 50], "large"),  # fully above it
    ([100, 499, 80, 50], "large"),  # one row above it
    ([100, 501, 80, 50], "small"),  # fully below it
])
def test_size_becomes_corners_and_the_water_line_decides_the_kind(tmp_path, box, kind):
    boxes, kinds, _ = read(tmp_path, [box])
    x, y, width, height = box
    assert boxes.tolist() == [[x, y, x + width, y + height]] and kinds == [kind]


def test_sloping_water_line_with_missing_points(tmp_path):
    edge = [[1, 400], [np.nan, np.nan], [1278, 600]]
    _, kinds, line = read(tmp_path, [[10, 450, 20, 20], [1200, 450, 20, 20]], edge)
    assert kinds == ["small", "large"]  # the same rows, but the line is lower on the right
    assert line.tolist() == [[0, 399], [1277, 599]]  # counted from 0, without the missing point


def test_empty_and_unknown_labels(tmp_path):
    boxes, kinds, _ = read(tmp_path, [])
    assert boxes.shape == (0, 4) and kinds == []
    with pytest.raises(UnknownLayout, match="N x 4"):
        read_modd2_frame_with_five_numbers(tmp_path)


def read_modd2_frame_with_five_numbers(tmp_path):
    from scipy.io import savemat

    savemat(tmp_path / "y.mat", {"annotations": {"sea_edge": np.array(FLAT, float), "obstacles": np.ones((2, 5))}})
    return read_modd2_frame(tmp_path / "y.mat", WIDTH, HEIGHT)


def test_prepared_dataset(data):
    assert dataset_name(data / "modd2") == "MODD2"
    frames = load_frames(data / "modd2")
    assert len(frames) == 30
    frame = frames["kope01-00-00000900-00000919/images/00000904L.jpg"]
    assert frame.index == 4 and frame.kinds == ["large", "small"]  # the position in the full video
    assert frame.boxes.tolist() == [[99, 449, 180, 550], [599, 699, 620, 710]]  # counted from 0
    assert frame.edge == [[0, 499], [1277, 499]]
    assert json.loads((data / "results" / "summary.json").read_text())["dataset"] == "MODD2"


def test_a_picture_without_a_label_stops_everything(tmp_path):
    make2(tmp_path / "modd2", frames=2)
    next((tmp_path / "modd2").glob("*/ground_truth/*.mat")).unlink()
    with pytest.raises(UnknownLayout, match="1 frames without a picture or a label"):
        run(prepare_data, "--data", tmp_path / "modd2", "--results", tmp_path, "--checks", tmp_path)


def test_results_of_the_two_datasets_never_mix(data, tmp_path):
    assert home("results", data / "modd2") == ROOT / "results" / "modd2"
    assert home("results", tmp_path) == ROOT / "results"


def config(**change):
    names = {day: [f"{day}-00-00000100-00000119", f"{day}-00-00000900-00000919"] for day in ("kope01", "kope02", "kope03")}
    return {"approved": True, "reason": "test", "train": names["kope01"], "val": names["kope02"], "test": names["kope03"], **change}


def split(data, folder, content):
    folder.mkdir()
    (folder / "split_b_config.json").write_text(json.dumps(content))
    run(make_splits, "--data", data / "modd2", "--splits", folder)
    return json.loads((folder / "summary.json").read_text())


def test_splits_use_every_downloaded_frame(data, tmp_path):
    summary = split(data, tmp_path / "splits", config())
    assert [summary["split_b"][part]["frames"] for part in make_splits.PARTS] == [10, 10, 10]


def test_one_day_in_two_parts_is_refused(data, tmp_path):
    good = config()
    mixed = config(train=good["train"] + good["val"][:1], val=good["val"][1:])
    with pytest.raises(SystemExit, match="kope02 is in more than one part"):
        split(data, tmp_path / "splits", mixed)


def test_packed_zip_can_be_prepared_again(data, tmp_path):
    run(pack_data, "--data", data / "modd2", "--out", tmp_path / "modd2.zip")
    with zipfile.ZipFile(tmp_path / "modd2.zip") as archive:
        archive.extractall(tmp_path / "again")
    run(prepare_data, "--data", tmp_path / "again", "--no-pictures", "--results", tmp_path / "results")
    for name in ("annotations.json", "kope01-00-00000100-00000119/labels/00000104L.txt"):
        assert (tmp_path / "again" / name).read_bytes() == (data / "modd2" / name).read_bytes()


def test_fetch_takes_every_4th_left_frame():
    fetch_modd2 = pytest.importorskip("scripts.fetch_modd2")
    names = [f"top/kope01-00-00000100-00000109/ground_truth/{n:08d}L.mat" for n in range(100, 110)] + ["top/"]
    assert [(position, frame) for _, position, frame in fetch_modd2.choose(names)] == [(0, "00000100L"), (4, "00000104L"), (8, "00000108L")]
