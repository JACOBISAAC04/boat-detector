import base64
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from service import app as service
from service.video import read_frames

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="needs ffmpeg: run the tests in Docker"
)
client = TestClient(service.app, raise_server_exceptions=False)
PHOTO = "samples/fishing_boat.jpg"


def ffmpeg(*options):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, options)], check=True)


def boat_clip(path, seconds=1, fps=5, size="640:480", codec=("-c:v", "libx264", "-pix_fmt", "yuv444p")):
    """Make a clip from the sample photo, in a format many browsers can't play."""
    ffmpeg("-loop", 1, "-framerate", fps, "-t", seconds, "-i", PHOTO, "-vf", f"scale={size}", *codec, path)
    return path


@pytest.fixture(autouse=True)
def temp_folder(tmp_path, monkeypatch):
    """Send the service's temp files to one folder, and check it is empty after every test."""
    folder = tmp_path / "service-temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield folder
    assert list(folder.iterdir()) == []


def save_video(body, path):
    prefix, data = body["annotated_video"].split(",")
    assert prefix == "data:video/mp4;base64"
    path.write_bytes(base64.b64decode(data))
    command = ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)]
    return json.loads(subprocess.run(command, capture_output=True, check=True).stdout)["streams"][0]


def test_boxes_per_frame_and_playable_clip(tmp_path):
    clip = boat_clip(tmp_path / "in.mp4")
    response = client.post("/detect/video?confidence=0.001", files={"anything": clip.read_bytes()})
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["fps"] == pytest.approx(5)
    assert [f["frame"] for f in body["frames"]] == [0, 1, 2, 3, 4]
    assert body["frames"][4]["time"] == pytest.approx(0.8)
    for frame, result in zip(read_frames(clip), body["frames"], strict=True):
        boxes, scores = service.detector.detect(frame, 0.001, service.SETTINGS["iou_threshold"])
        assert len(boxes) > 0
        got = [[b["x1"], b["y1"], b["x2"], b["y2"], b["score"]] for b in result["boxes"]]
        assert np.array(got) == pytest.approx(np.column_stack([boxes, scores]), abs=1e-3)

    video = save_video(body, tmp_path / "out.mp4")
    assert (video["codec_name"], video["pix_fmt"]) == ("h264", "yuv420p")
    assert (video["width"], video["height"], video["nb_read_frames"]) == (640, 480, "5")


def test_clip_without_boxes_for_the_web_page(tmp_path):
    clip = boat_clip(tmp_path / "in.mp4").read_bytes()
    drawn = client.post("/detect/video?confidence=0.001", content=clip).json()
    plain = client.post("/detect/video?confidence=0.001&draw=false", content=clip).json()
    assert plain["frames"] == drawn["frames"] and "annotated_video" not in plain

    (tmp_path / "plain.mp4").write_bytes(base64.b64decode(plain["plain_video"].split(",")[1]))
    before, after = next(read_frames(tmp_path / "in.mp4")), next(read_frames(tmp_path / "plain.mp4"))
    assert np.abs(before.astype(int) - after).mean() < 5  # only small compression changes


def test_raw_body_webm_and_odd_size(tmp_path):
    clip = boat_clip(tmp_path / "in.webm", size="321:241", codec=("-c:v", "libvpx-vp9", "-cpu-used", 8))
    response = client.post("/detect/video", content=clip.read_bytes())
    assert response.status_code == 200, response.text
    video = save_video(response.json(), tmp_path / "out.mp4")
    assert (video["width"], video["height"], video["pix_fmt"]) == (322, 242, "yuv420p")


def test_phone_rotation_is_applied(tmp_path):
    clip = boat_clip(tmp_path / "in.mp4")
    ffmpeg("-display_rotation", 90, "-i", clip, "-c", "copy", tmp_path / "turned.mp4")
    response = client.post("/detect/video", content=(tmp_path / "turned.mp4").read_bytes())
    video = save_video(response.json(), tmp_path / "out.mp4")
    assert (video["width"], video["height"]) == (480, 640)


def test_length_limit(tmp_path, monkeypatch):
    # The detector is not what we are testing here, so skip its work
    nothing = np.zeros((0, 4)), np.zeros(0)
    monkeypatch.setattr(service.detector, "detect", lambda *_: nothing)
    ok = boat_clip(tmp_path / "20.mp4", seconds=20, size="64:48")
    assert client.post("/detect/video", content=ok.read_bytes()).status_code == 200
    long = boat_clip(tmp_path / "21.mp4", seconds=21, size="64:48")
    text_error(client.post("/detect/video", content=long.read_bytes()), 400, "The limit is 20 s")


def text_error(response, status, words):
    assert response.status_code == status, response.text
    assert words in response.json()["detail"]


def test_no_file_and_empty_file():
    text_error(client.post("/detect/video"), 400, "No file")
    text_error(client.post("/detect/video", files={"file": ("a.mp4", b"")}), 400, "empty")


def test_wrong_types():
    playlist = b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n"
    for data in (b"just text", Path(PHOTO).read_bytes(), playlist):
        response = client.post("/detect/video", files={"file": ("a.mp4", data)})
        text_error(response, 415, "not a video")


def test_audio_only(tmp_path):
    ffmpeg("-f", "lavfi", "-i", "sine=duration=1", tmp_path / "a.mp4")
    text_error(client.post("/detect/video", content=(tmp_path / "a.mp4").read_bytes()), 415, "not a video")


def test_corrupt_clips(tmp_path):
    good = boat_clip(tmp_path / "in.mp4").read_bytes()
    text_error(client.post("/detect/video", content=good[: len(good) // 2]), 415, "damaged")

    # Keep the file's structure, but overwrite the pictures inside it
    start = good.index(b"mdat") + 4
    end = good.index(b"moov") - 4
    broken = good[:start] + b"\x00" * (end - start) + good[end:]
    text_error(client.post("/detect/video", content=broken), 400, "damaged")


def test_too_many_megabytes(monkeypatch):
    monkeypatch.setattr(service, "MAX_VIDEO_MB", 1)
    big = b"x" * (1024 * 1024 + 1)
    text_error(client.post("/detect/video", content=big), 413, "too large")


def test_temp_files_go_even_after_a_crash(tmp_path, monkeypatch, temp_folder):
    calls = []

    def crash(*_):
        calls.append(len(list(temp_folder.iterdir())))
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(service.detector, "detect", crash)
    clip = boat_clip(tmp_path / "in.mp4")
    assert client.post("/detect/video", content=clip.read_bytes()).status_code == 500
    assert calls == [1]  # the temp folder existed; the fixture checks that it is gone
