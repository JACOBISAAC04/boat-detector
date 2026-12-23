"""Compare models trained at different input sizes, to choose one. Split B validation only.

    python -m scripts.compare_sizes --data data/modd2 --models data/boat_modd2_split_b_640.onnx data/boat_modd2_split_b_960.onnx

It prints and saves the facts. Jacob makes the choice and writes the reason in docs/decisions.md.
"""

import argparse
from pathlib import Path

from scripts.benchmark import cpu_name, measure
from scripts.common import dataset_name, home, load_detector, load_frames, load_split, model_settings, safe_output, save_json
from scripts.evaluate import LOWEST_CONFIDENCE
from scripts.scoring import counts_at, map50

SAME_GROUPS = 640  # sort obstacles into the same size groups for every model, or the groups can't be compared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--models", type=Path, nargs="+", required=True, help=".onnx files")
    parser.add_argument("--runs", type=int, default=100, help="timed frames for each model and thread setting")
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.splits = args.splits or home("splits", args.data)

    out = safe_output(args.results or home("results", args.data), args.data) / "compare_sizes.json"
    frames = load_split(args.splits / "split_b" / "val.txt", load_frames(args.data))
    settings = model_settings()
    some = [frame.read() for frame in frames[:: max(1, len(frames) // 25)]]

    rows = []
    for model in args.models:
        detector = load_detector(model, 0)
        found = [detector.detect(frame.read(), LOWEST_CONFIDENCE, settings["iou_threshold"]) for frame in frames]
        sequences = {}
        for name in dict.fromkeys(frame.sequence for frame in frames):
            chosen = [i for i, frame in enumerate(frames) if frame.sequence == name]
            sequences[name] = map50([frames[i] for i in chosen], [found[i] for i in chosen])
        many, one = (measure(model, 0, threads, some, args.runs, settings) for threads in (0, 1))
        rows.append({
            "model": model.name, "input_size": detector.size, "map50": map50(frames, found), "map50_per_sequence": sequences,
            "at_confidence": counts_at(frames, found, settings["confidence"], SAME_GROUPS),
            "ms_per_frame": many["median_ms"], "ms_per_frame_1_thread": one["median_ms"],
            "cpu_seconds_per_frame_1_thread": one["cpu_seconds_per_frame"],
        })
        row, counts = rows[-1], rows[-1]["at_confidence"]
        print(f"\n{model.name}, input {detector.size} px")
        print(f"  mAP50 {row['map50']:.4f}, per sequence {[None if v is None else round(v, 4) for v in sequences.values()]}")
        print(f"  {row['ms_per_frame']:.0f} ms per frame, {row['ms_per_frame_1_thread']:.0f} ms with 1 thread")
        print(f"  found {counts['found']} of {counts['obstacles']} at confidence {counts['confidence']}, {counts['false_alarms']} false alarms")
        for name, group in counts["by_size_at_input"]["groups"].items():
            print(f"    {name} (measured at {SAME_GROUPS}): {group['found']} of {group['obstacles']}")
    save_json(out, {
        "dataset": dataset_name(args.data), "split": "split_b", "part": "val", "frames": len(frames), "cpu": cpu_name(),
        "nms_iou": settings["iou_threshold"], "note": "size groups are measured at 640 px for every model", "models": rows,
    })


if __name__ == "__main__":
    main()
