"""Score one model on one split. All four rows of the README table come from this script.

    python -m scripts.evaluate --data data/modd --split split_b --model models/yolo11n_coco.onnx --class-id 8 --name baseline_b
    python -m scripts.evaluate --data data/modd --split split_b --model models/boat_split_b.onnx --name onnx_b

"large" and "small" follow MODD: a large obstacle crosses the water's edge, a small one is
fully below it. They do not mean size in pixels, so recall is also given for real size groups.
"""

import argparse
import json
from datetime import date
from pathlib import Path

from scripts.common import dataset_name, home, load_detector, load_frames, load_split, model_settings, safe_output, save_json
from scripts.scoring import counts_at, map50

LOWEST_CONFIDENCE = 0.001  # mAP needs the weak guesses too


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--split", choices=["split_a", "split_b"], required=True)
    parser.add_argument("--part", choices=["val", "test"], default="test")
    parser.add_argument("--model", type=Path, required=True, help=".onnx or .pt")
    parser.add_argument("--class-id", type=int, default=0, help="0 for our models, 8 for COCO's boat")
    parser.add_argument("--name", required=True, help="name of the results file")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--force", action="store_true", help="score again, replacing the old file")
    args = parser.parse_args()
    args.splits = args.splits or home("splits", args.data)

    out = safe_output(args.results or home("results", args.data) / "eval", args.data) / f"{args.name}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists. Each test set should be scored once, at the end.")

    settings = model_settings()
    frames = load_split(args.splits / args.split / f"{args.part}.txt", load_frames(args.data))
    detector = load_detector(args.model, args.class_id)
    detections = [detector.detect(frame.read(), LOWEST_CONFIDENCE, settings["iou_threshold"]) for frame in frames]

    def score(chosen: list[int]) -> dict:
        some = [frames[i] for i in chosen], [detections[i] for i in chosen]
        return {"frames": len(chosen), "map50": map50(*some), **counts_at(*some, settings["confidence"], detector.size)}

    def score_sequences(names: list[str]) -> dict:
        return score([number for number, frame in enumerate(frames) if frame.sequence in names])

    groups = {}
    if args.split == "split_b" and args.part == "test":  # named in the config, before any training
        config = json.loads((args.splits / "split_b_config.json").read_text(encoding="utf-8"))
        groups = {name: {"sequences": names, **score_sequences(names)} for name, names in config.get("test_groups", {}).items()}
    result = {
        "name": args.name, "dataset": dataset_name(args.data), "model": args.model.name, "class_id": args.class_id,
        "input_size": detector.size, "split": args.split, "part": args.part, "frames": len(frames),
        "date": date.today().isoformat(), "nms_iou": settings["iou_threshold"], "map50": map50(frames, detections),
        "at_default_confidence": counts_at(frames, detections, settings["confidence"], detector.size),
        "at_lowest_confidence": counts_at(frames, detections, LOWEST_CONFIDENCE, detector.size),
        "test_groups": groups,
        "per_sequence": {name: score_sequences([name]) for name in dict.fromkeys(frame.sequence for frame in frames)},
    }
    save_json(out, result)
    print(f"mAP50 {result['map50']}")
    for name, row in [*groups.items(), *result["per_sequence"].items()]:
        print(f"  {name}: mAP50 {row['map50']}, recall {row['recall']}, {row['frames']} frames")
    default = result["at_default_confidence"]
    print(f"at confidence {default['confidence']}: recall {default['recall']}, false alarms {default['false_alarms']}, "
          f"of which {default['false_alarms_above_water']} mostly above the water line")
    for name, row in default["by_size_at_input"]["groups"].items():
        print(f"  {name}: found {row['found']} of {row['obstacles']}")


if __name__ == "__main__":
    main()
