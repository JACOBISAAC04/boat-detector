"""Does a model still see ordinary boats? Compares models on COCO val2017 boat photos and on kope82 (Split B validation).

    python -m scripts.coco_boats --download val
    python -m scripts.general_check --data data/modd2 --stock models/yolo11n_coco.onnx --old models/boat_modd2_split_b_640.onnx [--new NEW.onnx]

With --new it also applies the rule that was written down before training (docs/decisions.md, 24 Dec 2026).
There is no option for the test set, so it can't be used by mistake.
"""

import argparse
from pathlib import Path

from scripts.coco_boats import as_frame, read_list
from scripts.common import ROOT, dataset_name, home, load_detector, load_frames, load_split, safe_output, save_json
from scripts.evaluate import LOWEST_CONFIDENCE
from scripts.scoring import counts_at, map50

# The rule. Fixed before training, so not read from models/model.json, which is tuned again afterwards
NMS_LIMIT = 0.5
CONFIDENCE = 0.15
MIN_RECALL_GAIN = 0.10  # "clearly more COCO boats": at least 10 more of every 100
MAX_KOPE82_LOSS = 0.02  # mAP50


def score(model: Path, class_id: int, groups: dict) -> dict:
    detector = load_detector(model, class_id)
    row = {"model": model.name, "class_id": class_id, "input_size": detector.size}
    for name, frames in groups.items():
        found = [detector.detect(frame.read(), LOWEST_CONFIDENCE, NMS_LIMIT) for frame in frames]
        counts = counts_at(frames, found, CONFIDENCE, detector.size)
        keep = ("obstacles", "found", "recall", "false_alarms", "by_size_at_input")
        row[name] = {"map50": map50(frames, found), **{key: counts[key] for key in keep}}
        print(f"{model.name:32} {name:7} mAP50 {row[name]['map50']:.3f}  found {counts['found']} of {counts['obstacles']} "
              f"(recall {counts['recall']:.3f}), {counts['false_alarms']} false alarms", flush=True)
    return row


def verdict(old: dict, new: dict) -> dict:
    gain = new["coco"]["recall"] - old["coco"]["recall"]
    loss = old["kope82"]["map50"] - new["kope82"]["map50"]
    return {
        "coco_recall_gain": gain, "needed_gain": MIN_RECALL_GAIN, "kope82_map50_loss": loss, "allowed_loss": MAX_KOPE82_LOSS,
        "use": "new" if gain >= MIN_RECALL_GAIN and loss <= MAX_KOPE82_LOSS else "old",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--coco", type=Path, default=ROOT / "data" / "coco")
    parser.add_argument("--stock", type=Path, required=True, help="the COCO model, its boat class only")
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()

    out = safe_output(args.results or home("results", args.data), args.data) / "general_check.json"
    groups = {
        "coco": [as_frame("val", photo, args.coco) for photo in read_list("val")],
        "kope82": load_split(home("splits", args.data) / "split_b" / "val.txt", load_frames(args.data)),
    }
    models = {"stock": (args.stock, 8), "old": (args.old, 0)} | ({"new": (args.new, 0)} if args.new else {})
    rows = {name: score(model, class_id, groups) for name, (model, class_id) in models.items()}
    result = {
        "dataset": dataset_name(args.data), "coco_photos": len(groups["coco"]), "kope82_frames": len(groups["kope82"]),
        "nms_iou": NMS_LIMIT, "confidence": CONFIDENCE, "models": rows,
    }
    if args.new:
        result["rule"] = verdict(rows["old"], rows["new"])
        print("rule:", result["rule"])
    save_json(out, result)


if __name__ == "__main__":
    main()
