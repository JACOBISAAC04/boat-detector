"""List the worst misses and false alarms on Split B test, with pictures to study.

    python -m scripts.find_failures --data data/modd --model models/boat_split_b.onnx

Pictures go to data/failures, which git ignores. Jacob picks five and writes the captions.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from detector.boxes import iou, iou_with_all
from scripts.common import (
    Frame, dataset_name, draw_rectangles, home, load_detector, load_frames, load_split, model_settings, safe_output, save_image, save_json,
)
from scripts.evaluate import LOWEST_CONFIDENCE
from scripts.scoring import MATCH_IOU, match, mostly_above_water

GREEN, ORANGE, RED = (0, 200, 0), (0, 140, 255), (0, 0, 255)
NEARBY_FRAMES = 40  # the same miss a second later is not a new failure


def find(frame: Frame, boxes: np.ndarray, scores: np.ndarray, confidence: float) -> list[dict]:
    """All misses and false alarms in one frame, with facts that hint at the cause."""
    shown = scores >= confidence
    found = match(boxes[shown], scores[shown], frame.boxes)
    failures = []
    for number, (box, kind) in enumerate(zip(frame.boxes, frame.kinds)):
        if number in found:
            continue
        overlaps = iou_with_all(box, boxes)
        weak = overlaps >= MATCH_IOU
        if (weak & ~shown).any():
            hint = f"seen, but its score {scores[weak & ~shown].max():.2f} is under {confidence}"
        elif shown.any() and overlaps[shown].max() > 0.1:
            hint = f"a box is there, but it overlaps only {overlaps[shown].max():.2f}"
        else:
            hint = "nothing found here, even at the lowest confidence"
        width, height = box[2:] - box[:2]
        failures.append(dict(type="miss", kind=kind, box=box.tolist(), hint=hint, rank=float(width * height), size=f"{width:.0f}x{height:.0f} px"))
    for box, score in zip(boxes[shown][found == -1], scores[shown][found == -1]):
        overlap = iou_with_all(box, frame.boxes).max() if len(frame.boxes) else 0
        hint = f"overlaps a real obstacle by {overlap:.2f}" if overlap > 0.1 else "no labelled obstacle here"
        if mostly_above_water(box[None], frame)[0]:
            hint += ", mostly above the water line: maybe a moored boat without a label"
        width, height = box[2:] - box[:2]
        failures.append(dict(type="false_alarm", kind="", box=box.tolist(), hint=hint, rank=float(score), size=f"{width:.0f}x{height:.0f} px"))
    return [dict(frame=frame.id, sequence=frame.sequence, index=frame.index, **failure) for failure in failures]


def drop_repeats(failures: list[dict], limit: int) -> list[dict]:
    """Keep the worst first, and skip the same thing seen again in nearby frames."""
    kept = []
    for failure in sorted(failures, key=lambda item: -item["rank"]):
        repeat = any(
            failure["sequence"] == other["sequence"]
            and abs(failure["index"] - other["index"]) <= NEARBY_FRAMES
            and iou(failure["box"], other["box"]) > 0.2
            for other in kept
        )
        if not repeat:
            kept.append(failure)
        if len(kept) == limit:
            break
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=15, help="how many of each type")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.splits = args.splits or home("splits", args.data)

    out = safe_output(args.out or home("data/failures", args.data), args.data)
    settings = model_settings()
    frames = load_split(args.splits / "split_b" / "test.txt", load_frames(args.data))
    detector = load_detector(args.model, args.class_id)
    failures, detections = [], {}
    for frame in frames:
        boxes, scores = detector.detect(frame.read(), LOWEST_CONFIDENCE, settings["iou_threshold"])
        shown = scores >= settings["confidence"]
        detections[frame.id] = frame, boxes[shown], scores[shown]
        failures += find(frame, boxes, scores, settings["confidence"])

    for old in ("miss", "false_alarm"):
        shutil.rmtree(out / old, ignore_errors=True)  # pictures from an earlier run would confuse
    chosen = []
    for type_ in ("miss", "false_alarm"):
        for number, failure in enumerate(drop_repeats([f for f in failures if f["type"] == type_], args.limit), 1):
            frame, boxes, scores = detections[failure["frame"]]
            image = frame.read()
            draw_rectangles(image, frame.boxes, GREEN, ["real"] * len(frame.boxes))
            draw_rectangles(image, boxes, ORANGE, [f"{score:.2f}" for score in scores])
            draw_rectangles(image, np.array([failure["box"]]), RED, [""])
            failure["picture"] = f"{type_}/{number:02d}.jpg"
            save_image(out / failure["picture"], image)
            chosen.append(failure)
            print(f"{failure['picture']}  {failure['frame']}  {failure['kind']} {failure['size']}: {failure['hint']}")
    save_json(out / "failures.json", {
        "dataset": dataset_name(args.data),
        "confidence": settings["confidence"], "misses": sum(f["type"] == "miss" for f in failures),
        "false_alarms": sum(f["type"] == "false_alarm" for f in failures), "listed": chosen,
    })


if __name__ == "__main__":
    main()
