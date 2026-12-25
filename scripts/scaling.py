"""Measure what cheaper or sharper setups cost, for the scaling questions. Split B validation only.

    docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.scaling build --data data/modd2 --weights data/boat_modd2_coco_split_b_640.pt
    docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.scaling count --data data/modd2
    docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.scaling time --data data/modd2

build makes the INT8 and 480 px models in data/scaling. count finds the missed obstacles and false
alarms. time measures speed with 1 thread (about 2 minutes), so run nothing else beside it. The product doesn't change.
"""

import argparse
import io
import json
import os
import shutil
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from detector.boxes import nms
from detector.model import Detector
from scripts.benchmark import WARM_UP, cpu_name
from scripts.common import ROOT, Frame, dataset_name, home, load_frames, load_split, model_settings, safe_output, save_json
from scripts.ground_truth import read_modd2_frame
from scripts.prepare_data import clean_boxes
from scripts.scoring import counts_at, map50

BUILT = ROOT / "data" / "scaling"
MODELS = {
    "640 px (the product)": ROOT / "models" / model_settings()["file"],
    "INT8, 640 px": BUILT / "int8_640.onnx",
    "480 px": BUILT / "float_480.onnx",
}
LOWEST_CONFIDENCE = 0.001
CONFIDENCES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
CALIBRATION_FRAMES = 100  # training frames that show INT8 which numbers to expect
TILE, OVERLAP = 640, 0.15
WIDTH, HEIGHT = 1920, 1080
ROUNDS = 3  # the setups take turns, so a busy moment can't slow down only one of them


# ---------- build ----------

def build(args: argparse.Namespace) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from ultralytics import YOLO

    BUILT.mkdir(parents=True, exist_ok=True)
    copy = BUILT / "weights.pt"  # Ultralytics writes the export beside the weights
    shutil.copy(args.weights, copy)
    shutil.move(YOLO(str(copy)).export(format="onnx", imgsz=480, nms=False, device="cpu"), MODELS["480 px"])

    original = MODELS["640 px (the product)"]
    frames = load_split(args.splits / "split_b" / "train.txt", load_frames(args.data))
    frames = frames[:: len(frames) // CALIBRATION_FRAMES][:CALIBRATION_FRAMES]
    detector = Detector(str(original))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.frames = iter(frames)

        def get_next(self) -> dict | None:
            frame = next(self.frames, None)
            return None if frame is None else {detector.input_name: model_input(detector, frame.read())}

    prepared = BUILT / "prepared.onnx"
    quant_pre_process(str(original), str(prepared))
    quantize_static(
        str(prepared), str(MODELS["INT8, 640 px"]), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=last_steps(prepared),
    )
    print({name: f"{path.stat().st_size / 1e6:.1f} MB" for name, path in MODELS.items()})


def model_input(detector: Detector, image: np.ndarray) -> np.ndarray:
    from detector.letterbox import letterbox
    from detector.model import prepare

    return prepare(letterbox(image, detector.size)[0])


def last_steps(model: Path) -> list[str]:
    """The end of the network, where boxes (0 to 640) and scores (0 to 1) are put in one list.

    Rounding both to the same 256 steps would destroy the scores, so this part stays as it is.
    """
    import onnx

    names = [node.name for node in onnx.load(str(model)).graph.node]
    return [name for name in names if name.startswith("/model.23/") and not name.startswith(("/model.23/cv2", "/model.23/cv3"))]


# ---------- count ----------

def count(args: argparse.Namespace) -> dict:
    settings = model_settings()
    frames = load_split(args.splits / "split_b" / "val.txt", load_frames(args.data))
    images = [frame.read() for frame in frames]

    models = {}
    for name, path in MODELS.items():
        detector = Detector(str(path))
        found = [detector.detect(image, LOWEST_CONFIDENCE, settings["iou_threshold"]) for image in images]
        models[name] = {
            "file": path.name, "map50": map50(frames, found), **summary(frames, found, settings["confidence"]),
            "at_other_confidences": [summary(frames, found, confidence) for confidence in CONFIDENCES],
        }
        if path == MODELS["640 px (the product)"]:
            current = found
    return {
        "models": models,
        "every_2nd_frame": every_second(frames, current, settings["confidence"]),
        "old_boxes_on_later_frames": later_frames(args.data, frames, current, settings["confidence"]),
    }


def summary(frames: list[Frame], found: list, confidence: float) -> dict:
    row = counts_at(frames, found, confidence, 640)  # the same size groups for every setup
    return {
        "confidence": confidence, "obstacles": row["obstacles"], "found": row["found"], "missed": row["obstacles"] - row["found"],
        "false_alarms": row["false_alarms"], "false_alarms_on_water": row["false_alarms_on_water"],
        "missed_by_size": {name: group["obstacles"] - group["found"] for name, group in row["by_size_at_input"]["groups"].items()},
    }


def every_second(frames: list[Frame], found: list, confidence: float) -> dict:
    """Skip every other frame of our data and show the boxes of the frame before it instead."""
    rows = {}
    for start in (0, 1):  # which half is skipped is luck, so try both
        shown, reused, place = [], [], 0
        for number, frame in enumerate(frames):
            place = place + 1 if number and frame.sequence == frames[number - 1].sequence else 0
            skip = place > 0 and place % 2 != start
            shown.append(found[number - 1] if skip else found[number])
            reused.append(skip)
        old = [number for number, skip in enumerate(reused) if skip]
        rows[f"start {start}"] = {
            **summary(frames, shown, confidence), "frames_with_reused_boxes": len(old),
            "only_those_frames": {
                "reused": summary([frames[i] for i in old], [shown[i] for i in old], confidence),
                "detected": summary([frames[i] for i in old], [found[i] for i in old], confidence),
            },
        }
    return rows


def later_frames(data: Path, frames: list[Frame], found: list, confidence: float) -> dict:
    """Compare each frame's boxes with the labels 0 to 4 real video frames later.

    We only have every 4th picture, but the labels of all frames. So this shows the cost of
    reusing boxes at the full frame rate, without running the model on the missing pictures.
    "perfect_boxes" reuses the labels themselves, so everything it misses is movement, not the model.
    """
    with zipfile.ZipFile(data / "MODD2_annotations_v2.zip") as archive:
        files = {tuple(name.split("/")[i] for i in (1, 3)): name for name in archive.namelist() if name.endswith(".mat")}
        rows = {}
        for gap in range(5):
            later, boxes, perfect, moved = [], [], [], []
            for number, frame in enumerate(frames):
                name = files.get((frame.sequence, f"{int(frame.path.stem.rstrip('L')) + gap:08d}L.mat"))
                # The same starting frames for every gap, or the rows could not be compared
                if number + 1 == len(frames) or frames[number + 1].sequence != frame.sequence:
                    continue
                raw, kinds, edge = read_modd2_frame(io.BytesIO(archive.read(name)), frame.width, frame.height)
                truth, kinds, _ = clean_boxes(raw, kinds, frame.width, frame.height, matlab=True)
                later.append(replace(frame, boxes=truth, kinds=kinds, edge=edge.tolist()))
                boxes.append(found[number])
                perfect.append((frame.boxes, np.ones(len(frame.boxes))))
                if len(frame.boxes) == len(truth) == 1:  # one obstacle in both, so it is surely the same one
                    centres = (box[0, :2] / 2 + box[0, 2:] / 2 for box in (frame.boxes, truth))
                    moved.append(float(np.linalg.norm(np.subtract(*centres))))
            rows[f"{gap} frames later"] = {
                "frames": len(later), **summary(later, boxes, confidence), "perfect_boxes": summary(later, perfect, confidence),
                "median_movement_px": median(moved), "movement_measured_on": len(moved),
            }
    return rows


# ---------- time ----------

def starts(length: int) -> list[int]:
    """Where the tiles begin along one side: as few as possible, evenly spread, overlapping by at least OVERLAP."""
    number = int(np.ceil((length - TILE) / (TILE * (1 - OVERLAP)))) + 1
    return np.linspace(0, length - TILE, number).round().astype(int).tolist()


def detect_tiles(detector: Detector, image: np.ndarray, confidence: float, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Detect in each tile, move the boxes to their place in the frame, then remove duplicates once more."""
    boxes, scores = [], []
    for top in starts(image.shape[0]):
        for left in starts(image.shape[1]):
            some, sure = detector.detect(image[top : top + TILE, left : left + TILE], confidence, limit)
            boxes.append(some + [left, top, left, top])
            scores.append(sure)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    keep = nms(boxes, scores, limit)
    return boxes[keep], scores[keep]


def full_hd(image: np.ndarray) -> np.ndarray:
    """A 1920x1080 picture for timing only: cut to 16:9 and enlarged, so it holds no extra detail."""
    height, width = image.shape[:2]
    keep = round(width * HEIGHT / WIDTH)
    top = (height - keep) // 2
    return cv2.resize(image[top : top + keep], (WIDTH, HEIGHT))


def measure_time(args: argparse.Namespace) -> dict:
    cv2.setNumThreads(1)
    settings = model_settings()
    limits = settings["confidence"], settings["iou_threshold"]
    frames = load_split(args.splits / "split_b" / "val.txt", load_frames(args.data))
    images = [frame.read() for frame in frames[:: len(frames) // 50]]
    large = [full_hd(image) for image in images[::3]]

    detectors = {name: Detector(str(path), threads=1) for name, path in MODELS.items()}
    current = detectors["640 px (the product)"]
    setups = {name: (images, 70, lambda image, d=d: d.detect(image, *limits)) for name, d in detectors.items()}
    setups["1920x1080 shrunk to 640 px"] = large, 70, lambda image: current.detect(image, *limits)
    setups["1920x1080 in tiles"] = large, 15, lambda image: detect_tiles(current, image, *limits)

    rounds = {name: [] for name in setups}
    for _ in range(ROUNDS):
        for name, (pictures, runs, detect) in setups.items():
            for number in range(WARM_UP if runs > WARM_UP else 3):  # one tiled frame already runs the model many times
                detect(pictures[number % len(pictures)])
            times, cpu = [], time.process_time()
            for number in range(runs):
                start = time.perf_counter()
                detect(pictures[number % len(pictures)])
                times.append((time.perf_counter() - start) * 1000)
            rounds[name].append({
                "runs": runs, "median_ms": median(times), "p95_ms": float(np.percentile(times, 95)),
                "cpu_seconds_per_frame": (time.process_time() - cpu) / runs,
            })
    across, down = starts(WIDTH), starts(HEIGHT)
    return {
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "in_docker": Path("/.dockerenv").exists(), "threads": 1,
        "includes": "letterbox, model, NMS, mapping back. Not reading the file or drawing.",
        "tiles": {
            "frame": f"{WIDTH}x{HEIGHT}", "tile": TILE, "overlap_asked": OVERLAP, "number": len(across) * len(down),
            "left_edges": across, "top_edges": down,
            "overlap_real": [round(1 - (edges[1] - edges[0]) / TILE, 3) for edges in (across, down)],
        },
        "setups": {name: {
            **{key: median(row[key] for row in rows) for key in ("median_ms", "p95_ms", "cpu_seconds_per_frame")}, "rounds": rows,
        } for name, rows in rounds.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["build", "count", "time"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--weights", type=Path, help="the .pt file, only for build")
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.splits = args.splits or home("splits", args.data)
    if args.step == "build":
        return build(args)

    out = safe_output(args.results or home("results", args.data), args.data) / "scaling.json"
    saved = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    saved.update({"dataset": dataset_name(args.data), "split": "split_b", "part": "val"})
    saved[args.step] = count(args) if args.step == "count" else measure_time(args)
    save_json(out, saved)


if __name__ == "__main__":
    main()
