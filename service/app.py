"""The model service: one shared detector behind a small HTTP API."""

import base64
import json
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from detector.draw import draw_boxes
from detector.images import CorruptImage, ImageTooLarge, UnsupportedImage, decode_image
from detector.model import Detector
from service.uploads import read_upload
from service.video import BadClip, UnsupportedClip, annotate_clip

MODELS = Path(__file__).parent.parent / "models"
SETTINGS = json.loads((MODELS / "model.json").read_text(encoding="utf-8"))
MAX_IMAGE_MB = 25
MAX_VIDEO_MB = 200
IMAGE_ERRORS = {UnsupportedImage: 415, ImageTooLarge: 413, CorruptImage: 400}

Confidence = Annotated[float, Query(ge=0, le=1)]

app = FastAPI(title="Boat obstacle detector")
# Loaded once at startup, so the service only answers when the model is ready
detector = Detector(str(MODELS / SETTINGS["file"]), SETTINGS["class_ids"])


@app.get("/health")
def health() -> dict:
    return {
        "ready": True,
        "model": SETTINGS["name"],
        "version": SETTINGS["version"],
        "placeholder": SETTINGS["placeholder"],
        "note": SETTINGS["note"],
        "confidence": SETTINGS["confidence"],
    }


def to_json(boxes: np.ndarray, scores: np.ndarray) -> list[dict]:
    names = ("x1", "y1", "x2", "y2", "score")
    return [dict(zip(names, map(float, (*box, score)))) for box, score in zip(boxes, scores)]


def data_url(media_type: str, data: bytes) -> str:
    """Pack a file into text, so it fits in JSON and a page can show it directly."""
    return f"data:{media_type};base64,{base64.b64encode(data).decode()}"


@app.post("/detect")
async def detect(request: Request, confidence: Confidence = SETTINGS["confidence"]) -> dict:
    data = await read_upload(request, MAX_IMAGE_MB)
    # Detection is slow CPU work, so a worker thread does it and /health keeps answering
    return await run_in_threadpool(detect_image, data, confidence)


def detect_image(data: bytes, confidence: float) -> dict:
    try:
        image = decode_image(data)
    except tuple(IMAGE_ERRORS) as error:
        raise HTTPException(IMAGE_ERRORS[type(error)], str(error)) from error

    boxes, scores = detector.detect(image, confidence, SETTINGS["iou_threshold"])
    _, jpeg = cv2.imencode(".jpg", draw_boxes(image, boxes, scores))
    return {
        "width": image.shape[1],
        "height": image.shape[0],
        "boxes": to_json(boxes, scores),
        "annotated_image": data_url("image/jpeg", jpeg.tobytes()),
    }


@app.post("/detect/video")
async def detect_video(
    request: Request, confidence: Confidence = SETTINGS["confidence"], draw: bool = True
) -> dict:
    """draw=false returns the clip without boxes, for the web page, which draws its own."""
    data = await read_upload(request, MAX_VIDEO_MB)
    return await run_in_threadpool(detect_clip, data, confidence, draw)


def detect_clip(data: bytes, confidence: float, draw: bool) -> dict:
    try:
        fps, results, mp4 = annotate_clip(
            data, detector, confidence, SETTINGS["iou_threshold"], draw
        )
    except BadClip as error:
        status = 415 if isinstance(error, UnsupportedClip) else 400
        raise HTTPException(status, str(error)) from error

    return {
        "fps": fps,
        "frames": [
            {"frame": number, "time": number / fps, "boxes": to_json(boxes, scores)}
            for number, (boxes, scores) in enumerate(results)
        ],
        "annotated_video" if draw else "plain_video": data_url("video/mp4", mp4),
    }
