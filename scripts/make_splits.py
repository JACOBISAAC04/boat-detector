"""Make Split A (random frames) and Split B (whole sequences).

    python -m scripts.make_splits --data data/modd

Split B's sequences come from splits/split_b_config.json. Jacob fills it in, writes the
reason, and sets "approved" to true before any training.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.common import ROOT, Frame, load_frames, safe_output, save_json

PARTS = ("train", "val", "test")
EVERY = 4  # neighbouring video frames are nearly the same picture


def split_b(frames: list[Frame], config: dict) -> dict[str, list[Frame]]:
    """Put each whole sequence in exactly one part."""
    if config["approved"] is not True or not config["reason"].strip():
        raise SystemExit("Split B is not approved. Fill in splits/split_b_config.json, with a reason, first.")
    chosen = Counter(name for part in PARTS for name in config[part])
    repeated = [name for name, times in chosen.items() if times > 1]
    if repeated:
        raise SystemExit(f"Sequences in more than one part: {repeated}")
    known = {frame.sequence for frame in frames}
    if set(chosen) != known:
        raise SystemExit(f"Not placed: {sorted(known - set(chosen))}. Not in the data: {sorted(set(chosen) - known)}")
    return {part: [f for f in frames if f.sequence in config[part]] for part in PARTS}


def split_a(frames: list[Frame], sizes: dict[str, int], seed: int) -> dict[str, list[Frame]]:
    """Shuffle all frames and cut them into parts of the same sizes as Split B."""
    shuffled = random.Random(seed).sample(frames, len(frames))
    result, start = {}, 0
    for part in PARTS:
        result[part] = sorted(shuffled[start : start + sizes[part]], key=lambda f: (f.sequence, f.index))
        start += sizes[part]
    return result


def describe_part(frames: list[Frame]) -> dict:
    kinds = Counter(kind for frame in frames for kind in frame.kinds)
    return {
        "frames": len(frames), "empty_frames": sum(not f.kinds for f in frames),
        "large": kinds["large"], "small": kinds["small"],
        "sequences": sorted({f.sequence for f in frames}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=ROOT / "splits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="replace existing lists (never after seeing a test score)")
    args = parser.parse_args()

    out = safe_output(args.splits, args.data)
    if (out / "summary.json").exists() and not args.force:
        raise SystemExit("The splits already exist. They must not change once training has started.")
    config = json.loads((out / "split_b_config.json").read_text(encoding="utf-8"))

    pool = [frame for frame in load_frames(args.data).values() if frame.index % EVERY == 0]
    b = split_b(pool, config)
    a = split_a(pool, {part: len(b[part]) for part in PARTS}, args.seed)

    for name, split in (("split_a", a), ("split_b", b)):
        for part in PARTS:
            file = out / name / f"{part}.txt"
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("".join(f"{frame.id}\n" for frame in split[part]), encoding="utf-8", newline="\n")
    summary = {name: {part: describe_part(split[part]) for part in PARTS} for name, split in (("split_a", a), ("split_b", b))}
    save_json(out / "summary.json", {"every": EVERY, "seed": args.seed, **summary})
    for name in ("split_a", "split_b"):
        for part in PARTS:
            print(name, part, summary[name][part])
    for part in ("val", "test"):
        for kind in ("large", "small"):
            if summary["split_b"][part][kind] == 0:
                print(f"WARNING: Split B {part} has no {kind} obstacles")


if __name__ == "__main__":
    main()
