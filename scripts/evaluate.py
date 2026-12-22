"""Score one model on one split. All four rows of the README table come from this script.

    python -m scripts.evaluate --data data/modd --split split_b --model models/yolo11n_coco.onnx --class-id 8 --name baseline_b
    python -m scripts.evaluate --data data/modd --split split_b --model models/boat_split_b.onnx --name onnx_b

"large" and "small" follow MODD: a large obstacle crosses the water's edge, a small one is
fully below it. They do not mean size in pixels.
"""

import argparse
from datetime import date
from pathlib import Path

from scripts.common import ROOT, load_detector, load_frames, load_split, model_settings, safe_output, save_json
from scripts.scoring import counts_at, map50

LOWEST_CONFIDENCE = 0.001  # mAP needs the weak guesses too


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=ROOT / "splits")
    parser.add_argument("--split", choices=["split_a", "split_b"], required=True)
    parser.add_argument("--part", choices=["val", "test"], default="test")
    parser.add_argument("--model", type=Path, required=True, help=".onnx or .pt")
    parser.add_argument("--class-id", type=int, default=0, help="0 for our models, 8 for COCO's boat")
    parser.add_argument("--name", required=True, help="name of the results file")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "eval")
    parser.add_argument("--force", action="store_true", help="score again, replacing the old file")
    args = parser.parse_args()

    out = safe_output(args.results, args.data) / f"{args.name}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists. Each test set should be scored once, at the end.")

    settings = model_settings()
    frames = load_split(args.splits / args.split / f"{args.part}.txt", load_frames(args.data))
    detector = load_detector(args.model, args.class_id)
    detections = [detector.detect(frame.read(), LOWEST_CONFIDENCE, settings["iou_threshold"]) for frame in frames]

    per_sequence = {}
    for name in dict.fromkeys(frame.sequence for frame in frames):
        chosen = [number for number, frame in enumerate(frames) if frame.sequence == name]
        some_frames, some_detections = [frames[i] for i in chosen], [detections[i] for i in chosen]
        per_sequence[name] = {
            "frames": len(chosen), "map50": map50(some_frames, some_detections),
            **counts_at(some_frames, some_detections, settings["confidence"]),
        }
    result = {
        "name": args.name, "model": args.model.name, "class_id": args.class_id,
        "split": args.split, "part": args.part, "frames": len(frames), "date": date.today().isoformat(),
        "nms_iou": settings["iou_threshold"], "map50": map50(frames, detections),
        "at_default_confidence": counts_at(frames, detections, settings["confidence"]),
        "at_lowest_confidence": counts_at(frames, detections, LOWEST_CONFIDENCE),
        "per_sequence": per_sequence,
    }
    save_json(out, result)
    print(f"mAP50 {result['map50']}")
    for name, row in per_sequence.items():
        print(f"  {name}: mAP50 {row['map50']}, recall {row['recall']}, {row['frames']} frames")
    print("at default confidence:", result["at_default_confidence"])


if __name__ == "__main__":
    main()
