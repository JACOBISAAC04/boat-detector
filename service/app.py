"""The model service: one shared detector behind a small HTTP API."""

import json
from pathlib import Path

from fastapi import FastAPI

from detector.model import Detector

MODELS = Path(__file__).parent.parent / "models"
SETTINGS = json.loads((MODELS / "model.json").read_text(encoding="utf-8"))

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
    }
