import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from detector.images import decode_image
from detector.model import Detector
from service import app as service

BOAT = Path("samples/fishing_boat.jpg").read_bytes()
client = TestClient(service.app, raise_server_exceptions=False)


def make_image(size=(64, 48), kind="JPEG", **options) -> bytes:
    file = io.BytesIO()
    Image.new("RGB", size, "navy").save(file, kind, **options)
    return file.getvalue()


@pytest.mark.parametrize("confidence", [service.SETTINGS["confidence"], 0.001])
def test_api_boxes_equal_detector_boxes(confidence):
    settings = service.SETTINGS
    detector = Detector(f"models/{settings['file']}", settings["class_ids"])
    boxes, scores = detector.detect(decode_image(BOAT), confidence, settings["iou_threshold"])
    if confidence == 0.001:  # low enough that any model has something to compare
        assert len(boxes) > 0

    response = client.post(f"/detect?confidence={confidence}", files={"file": BOAT})
    got = [[b["x1"], b["y1"], b["x2"], b["y2"], b["score"]] for b in response.json()["boxes"]]
    assert np.array(got).reshape(-1, 5) == pytest.approx(np.column_stack([boxes, scores]), abs=1e-3)


def test_annotated_copy_is_a_jpeg_of_the_same_size():
    body = client.post("/detect", files={"file": BOAT}).json()
    prefix, data = body["annotated_image"].split(",")
    assert prefix == "data:image/jpeg;base64"
    annotated = Image.open(io.BytesIO(base64.b64decode(data)))
    assert annotated.size == (body["width"], body["height"]) == (1280, 960)


def test_any_field_name_and_raw_body_give_the_same_answer():
    expected = client.post("/detect", files={"file": BOAT}).json()
    assert client.post("/detect", files={"whatever": ("a.bin", BOAT)}).json() == expected
    assert client.post("/detect", content=BOAT).json() == expected
    form_type = {"content-type": "application/x-www-form-urlencoded"}  # what curl sends by default
    assert client.post("/detect", content=BOAT, headers=form_type).json() == expected


def test_exif_rotation_is_applied():
    exif = Image.Exif()
    exif[274] = 6  # "turn me 90 degrees clockwise to view"
    body = client.post("/detect", content=make_image((64, 48), exif=exif)).json()
    assert (body["width"], body["height"]) == (48, 64)


def test_every_image_kind_is_accepted():
    for kind in ("JPEG", "PNG", "WEBP", "BMP"):
        assert client.post("/detect", content=make_image(kind=kind)).status_code == 200


def text_error(response, status, words):
    assert response.status_code == status, response.text
    assert words in response.json()["detail"]


def test_no_file():
    text_error(client.post("/detect"), 400, "No file")
    text_error(client.post("/detect", files={"note": (None, "hello")}), 400, "No file")


def test_empty_file():
    text_error(client.post("/detect", files={"file": ("a.jpg", b"")}), 400, "empty")


def test_text_renamed_to_jpg():
    text_error(client.post("/detect", files={"file": ("a.jpg", b"just text")}), 415, "not an image")


def test_wrong_type():
    text_error(client.post("/detect", content=make_image(kind="GIF")), 415, "not an image")
    text_error(client.post("/detect", content=b"%PDF-1.7 ..."), 415, "not an image")


def test_corrupt_image():
    text_error(client.post("/detect", content=BOAT[: len(BOAT) // 2]), 400, "damaged")


def test_too_many_megabytes(monkeypatch):
    monkeypatch.setattr(service, "MAX_IMAGE_MB", 1)
    big = b"x" * (1024 * 1024 + 1)
    text_error(client.post("/detect", content=big), 413, "too large")
    text_error(client.post("/detect", files={"file": big}), 413, "too large")


def test_too_many_pixels():
    text_error(client.post("/detect", content=make_image((9000, 9000), "PNG")), 413, "megapixels")


def test_broken_form():
    headers = {"content-type": "multipart/form-data"}
    text_error(client.post("/detect", content=b"abc", headers=headers), 400, "not valid")
    headers = {"content-type": "multipart/form-data; boundary=x"}
    text_error(client.post("/detect", content=b"abc", headers=headers), 400, "not valid")


@pytest.mark.parametrize("value", ["2", "-1", "abc", "nan"])
def test_bad_confidence(value):
    assert client.post(f"/detect?confidence={value}", content=BOAT).status_code == 422
