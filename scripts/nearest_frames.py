"""How close is each test frame to something the model trained on? Evidence for the A and B gap.

    python -m scripts.nearest_frames --data data/modd

For every test frame it finds the most similar training frame, by comparing small grey copies.
Numbers go to results. Pictures go to data/nearest, which git ignores.
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from scripts.common import dataset_name, home, load_frames, load_split, safe_output, save_image, save_json, sheet


def thumbnail(image: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--pictures", type=Path)
    parser.add_argument("--count", type=int, default=6, help="how many pairs to draw")
    args = parser.parse_args()
    args.splits = args.splits or home("splits", args.data)

    results = safe_output(args.results or home("results", args.data), args.data)
    pictures = safe_output(args.pictures or home("data/nearest", args.data), args.data)
    frames = load_frames(args.data)
    report = {"dataset": dataset_name(args.data), "measure": "average grey difference (0-255) between 64x48 copies; lower is more alike"}
    for split in ("split_a", "split_b"):
        train, test = (load_split(args.splits / split / f"{part}.txt", frames) for part in ("train", "test"))
        train_small = np.stack([thumbnail(frame.read()) for frame in train])
        pairs = []
        for frame in test:
            differences = np.abs(train_small - thumbnail(frame.read())).mean(axis=1)
            best = int(differences.argmin())
            pairs.append((frame, train[best], float(differences[best])))
        same = [(a, b) for a, b, _ in pairs if a.sequence == b.sequence]
        gaps = [abs(a.index - b.index) for a, b in same]
        report[split] = {
            "test_frames": len(pairs),
            "median_difference": float(np.median([difference for *_, difference in pairs])),
            "nearest_is_same_sequence_percent": round(100 * len(same) / len(pairs), 1),
            "median_frames_apart_when_same_sequence": float(np.median(gaps)) if gaps else None,
        }
        print(split, report[split])

        images, captions = [], []
        for a, b, difference in random.Random(0).sample(pairs, min(args.count, len(pairs))):
            images += [a.read(), b.read()]
            captions += [f"TEST {a.id}", f"nearest TRAIN {b.id} (diff {difference:.1f})"]
        save_image(pictures / f"{split}.jpg", sheet(images, captions, 2, 480))
    save_json(results / "nearest_frames.json", report)
    print(f"pictures in {pictures}")


if __name__ == "__main__":
    main()
