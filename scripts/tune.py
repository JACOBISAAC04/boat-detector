"""Choose the NMS limit and the default confidence on Split B validation, and nothing else.

    python -m scripts.tune --data data/modd --model models/boat_split_b.onnx          # look first
    python -m scripts.tune --data data/modd --model models/boat_split_b.onnx --apply  # write models/model.json
    ... --iou-threshold 0.6 --confidence 0.15 --apply                                 # our own choice instead

There is no option to pick another split, so the test set can't be used by mistake.
"""

import argparse
from pathlib import Path

import numpy as np

from scripts.common import ROOT, dataset_name, home, load_detector, load_frames, load_split, model_settings, safe_output, save_json
from scripts.evaluate import LOWEST_CONFIDENCE
from scripts.scoring import counts_at, map50

NMS_LIMITS = [round(value, 2) for value in np.arange(0.3, 0.81, 0.05)]
CONFIDENCES = [round(value, 2) for value in np.arange(0.05, 0.91, 0.05)]


def f1(row: dict) -> float:
    """One number that is high only when recall and precision are both high."""
    recall, precision = row["recall"] or 0, row["precision"] or 0
    return 2 * recall * precision / (recall + precision) if recall + precision else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--iou-threshold", type=float, choices=NMS_LIMITS, help="our choice, instead of the best mAP50")
    parser.add_argument("--confidence", type=float, choices=CONFIDENCES, help="our choice, instead of the best F1")
    parser.add_argument("--apply", action="store_true", help="save the choice in models/model.json")
    args = parser.parse_args()
    args.splits = args.splits or home("splits", args.data)

    out = safe_output(args.results or home("results", args.data), args.data) / "tune.json"
    model_json = ROOT / "models" / "model.json"
    if args.apply:
        safe_output(model_json, args.data)

    frames = load_split(args.splits / "split_b" / "val.txt", load_frames(args.data))
    detector = load_detector(args.model, args.class_id)
    # The model runs once per frame. Only NMS is repeated for each limit.
    proposals = [detector.propose(frame.read(), LOWEST_CONFIDENCE) for frame in frames]
    by_limit = {limit: [detector.finish(p, limit) for p in proposals] for limit in NMS_LIMITS}

    scores = {limit: map50(frames, detections) for limit, detections in by_limit.items()}
    if not any(scores.values()):
        raise SystemExit("The model found nothing on Split B validation, so there is nothing to choose.")
    suggested_limit = max(NMS_LIMITS, key=lambda limit: (round(scores[limit], 4), -limit))  # a tie goes to fewer duplicates
    best_limit = args.iou_threshold or suggested_limit

    rows = [counts_at(frames, by_limit[best_limit], confidence, detector.size) for confidence in CONFIDENCES]
    for row in rows:
        row["f1"] = f1(row)
    suggested = max(rows, key=lambda row: row["f1"])
    best = next(row for row in rows if row["confidence"] == args.confidence) if args.confidence else suggested
    at_limit = {limit: counts_at(frames, by_limit[limit], best["confidence"], detector.size) for limit in NMS_LIMITS}

    for limit in NMS_LIMITS:
        print(f"NMS {limit:.2f}  mAP50 {scores[limit]:.4f}  at confidence {best['confidence']}: found {at_limit[limit]['found']}, "
              f"false alarms {at_limit[limit]['false_alarms']}{'  <- chosen' if limit == best_limit else ''}")
    for row in rows:
        print(f"confidence {row['confidence']:.2f}  F1 {row['f1']:.3f}  recall {row['recall']:.3f}  "
              f"missed {row['obstacles'] - row['found']}  false alarms {row['false_alarms']}, per frame {row['false_alarms_per_frame']:.2f}{'  <- chosen' if row is best else ''}")
    save_json(out, {
        "dataset": dataset_name(args.data), "model": args.model.name, "split": "split_b", "part": "val", "frames": len(frames),
        "chosen": {"iou_threshold": best_limit, "confidence": best["confidence"]},
        "suggested": {"iou_threshold": suggested_limit, "confidence": suggested["confidence"]},
        "nms": [{"iou_threshold": limit, "map50": scores[limit], "at_chosen_confidence": at_limit[limit]} for limit in NMS_LIMITS], "confidence": rows,
    })
    if args.apply:
        save_json(model_json, {**model_settings(), "iou_threshold": best_limit, "confidence": best["confidence"]})


if __name__ == "__main__":
    main()
