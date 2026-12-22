"""Turn MODD into YOLO labels, and show us what the data looks like.

    python -m scripts.prepare_data --data data/modd --inspect   # only describe one gt.mat
    python -m scripts.prepare_data --data data/modd

Labels go beside the images (<sequence>/labels/), where Ultralytics looks for them.
Numbers go to results/data. Pictures go to data/checks, which git ignores, because we
have not confirmed that MODD frames may be shared.
"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.common import ROOT, Frame, draw_rectangles, load_frames, safe_output, save_image, save_json, sheet
from scripts.ground_truth import UnknownLayout, describe, loadmat, read_ground_truth

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
COLOURS = {"large": (0, 200, 0), "small": (0, 140, 255)}  # green, orange


def find_sequences(data: Path) -> list[Path]:
    folders = [file.parent for file in data.rglob("gt.mat") if (file.parent / "images").is_dir()]
    if not folders:
        raise SystemExit(f"No folders with both gt.mat and images/ under {data}")
    return sorted(folders, key=lambda folder: natural(folder.relative_to(data).as_posix()))


def natural(name: str) -> list:
    """Sort key that puts 2.jpg before 10.jpg."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def clean_boxes(
    raw: np.ndarray, kinds: list[str], width: int, height: int, matlab: bool
) -> tuple[np.ndarray, list[str], list[tuple[str, list]]]:
    """Fix what can be fixed, drop what can't, and list every change as (problem, raw box)."""
    boxes, kept_kinds, problems = [], [], []
    for original, kind in zip(raw, kinds):
        note = lambda problem: problems.append((problem, original.tolist()))
        if not np.isfinite(original).all():
            note("not a number: dropped")
            continue
        # MATLAB counts pixels from 1 and includes the last one: pixels 1 to 640 become 0 to 640
        x1, y1, x2, y2 = original - [1, 1, 0, 0] if matlab else original
        if x2 < x1 or y2 < y1:
            note("corners swapped: fixed")
            x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        inside = np.clip([x1, y1, x2, y2], 0, [width, height, width, height])
        if inside[2] <= inside[0] or inside[3] <= inside[1]:
            note("no area inside the image: dropped")
            continue
        if not np.allclose(inside, [x1, y1, x2, y2]):
            note("partly outside the image: clipped")
        if any(np.allclose(inside, other) for other in boxes):
            note("same box twice in one frame: dropped")
            continue
        boxes.append(inside)
        kept_kinds.append(kind)
    return np.array(boxes).reshape(-1, 4), kept_kinds, problems


def yolo_lines(boxes: np.ndarray, width: int, height: int) -> str:
    """One line per box: class 0, then centre x, centre y, width and height as fractions."""
    lines = []
    for x1, y1, x2, y2 in boxes:
        values = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height
        lines.append("0 " + " ".join(f"{value:.6f}" for value in values))
    return "\n".join(lines) + ("\n" if lines else "")


def prepare_sequence(folder: Path, data: Path, matlab: bool) -> tuple[list[dict], list[dict], list[np.ndarray]]:
    truth = read_ground_truth(folder / "gt.mat")
    images = sorted((f for f in (folder / "images").iterdir() if f.suffix.lower() in IMAGE_TYPES), key=lambda f: natural(f.name))
    if len(images) != len(truth["large"]):
        raise UnknownLayout(
            f"{folder}: {len(images)} images but {len(truth['large'])} label entries. "
            "Find out which frames the labels belong to before going on."
        )

    sequence = folder.relative_to(data).as_posix()
    labels = folder / "labels"
    labels.mkdir(exist_ok=True)
    records, problems, raw_boxes = [], [], []
    for index, image in enumerate(images):
        with Image.open(image) as opened:
            width, height = opened.size
        raw = np.concatenate([truth["large"][index], truth["small"][index]])
        kinds = ["large"] * len(truth["large"][index]) + ["small"] * len(truth["small"][index])
        boxes, kinds, found = clean_boxes(raw, kinds, width, height, matlab)
        (labels / f"{image.stem}.txt").write_text(yolo_lines(boxes, width, height), newline="\n")

        name = image.relative_to(data).as_posix()
        records.append(dict(id=name, sequence=sequence, index=index, width=width, height=height, boxes=boxes.tolist(), kinds=kinds))
        problems += [dict(frame=name, problem=problem, raw_box=box) for problem, box in found]
        raw_boxes.append(raw)
    return records, problems, raw_boxes


def stats_table(frames: list[Frame]) -> list[dict]:
    rows = []
    for name in dict.fromkeys(frame.sequence for frame in frames):
        rows.append(stats_row(name, [frame for frame in frames if frame.sequence == name]))
    return rows + [stats_row("all", frames)]


def stats_row(name: str, frames: list[Frame]) -> dict:
    boxes = np.concatenate([frame.boxes for frame in frames])
    kinds = Counter(kind for frame in frames for kind in frame.kinds)
    sizes = np.sqrt((boxes[:, 2:] - boxes[:, :2]).prod(axis=1))  # side of a square with the same area
    p10, median, p90 = np.percentile(sizes, [10, 50, 90]).round(1).tolist() if len(sizes) else ("", "", "")
    empty = sum(len(frame.boxes) == 0 for frame in frames)
    return {
        "sequence": name, "frames": len(frames), "empty_percent": round(100 * empty / len(frames), 1),
        "boxes": len(boxes), "large": kinds["large"], "small": kinds["small"],
        "size_p10_px": p10, "size_median_px": median, "size_p90_px": p90,
    }


def with_boxes(frame: Frame) -> np.ndarray:
    image = frame.read()
    for kind, colour in COLOURS.items():
        chosen = [i for i, k in enumerate(frame.kinds) if k == kind]
        draw_rectangles(image, frame.boxes[chosen], colour, [kind] * len(chosen))
    return image


def coordinate_clues(raw: np.ndarray, frames: list[Frame]) -> dict:
    """Facts that show whether boxes count from 0 or 1, and are corners rather than sizes."""
    raw = raw[np.isfinite(raw).all(axis=1)]
    if not len(raw):
        return {"boxes": 0}
    return {
        "boxes": len(raw),
        "image_sizes": sorted({f"{frame.width}x{frame.height}" for frame in frames}),
        "smallest": raw.min(axis=0).tolist(),
        "largest": raw.max(axis=0).tolist(),
        "all_whole_numbers": bool((raw == raw.round()).all()),
        "second_corner_before_first": int(((raw[:, 2] < raw[:, 0]) | (raw[:, 3] < raw[:, 1])).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder that holds the MODD sequences")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "data")
    parser.add_argument("--checks", type=Path, default=ROOT / "data" / "checks")
    parser.add_argument("--coordinates", choices=["matlab", "zero"], default="matlab", help="count pixels from 1 or from 0")
    parser.add_argument("--inspect", action="store_true", help="describe the first gt.mat and stop")
    parser.add_argument("--no-pictures", action="store_true", help="labels only (for Colab)")
    args = parser.parse_args()

    sequences = find_sequences(args.data)
    if args.inspect:
        file = sequences[0] / "gt.mat"
        print(describe({k: v for k, v in loadmat(file).items() if not k.startswith("__")}, str(file)))
        return
    results, checks = safe_output(args.results, args.data), safe_output(args.checks, args.data)

    records, problems, raw = [], [], []
    for folder in sequences:
        new_records, new_problems, new_raw = prepare_sequence(folder, args.data, args.coordinates == "matlab")
        records, problems, raw = records + new_records, problems + new_problems, raw + new_raw

    clues_raw = np.concatenate(raw)
    swapped = sum(problem["problem"].startswith("corners swapped") for problem in problems)
    if swapped > 0.1 * max(1, len(clues_raw)):
        raise SystemExit(f"{swapped} of {len(clues_raw)} boxes have swapped corners. They may be x, y, width, height instead.")

    (args.data / "annotations.json").write_text(json.dumps(records), encoding="utf-8", newline="\n")
    frames = list(load_frames(args.data).values())

    table = stats_table(frames)
    save_table(results / "stats.csv", table)
    save_table(results / "problems.csv", problems or [dict(frame="", problem="none found", raw_box="")])
    counts = Counter(problem["problem"] for problem in problems)
    save_json(results / "summary.json", {
        "sequences": len(sequences), "frames": len(frames), "coordinates_read_as": args.coordinates,
        "problems": dict(counts), "raw_coordinates": coordinate_clues(clues_raw, frames),
    })
    for row in table:
        print(row)
    print("problems:", dict(counts))
    if args.no_pictures:
        return

    chosen = random.Random(0).sample(frames, min(20, len(frames)))
    for number, frame in enumerate(chosen, 1):
        save_image(checks / f"random_{number:02d}.jpg", with_boxes(frame))
    save_image(checks / "overview.jpg", sheet([with_boxes(f) for f in chosen], [f.id for f in chosen], 4, 480))
    middles = [group[len(group) // 2] for group in (
        [f for f in frames if f.sequence == row["sequence"]] for row in table[:-1])]
    save_image(checks / "contact_sheet.jpg", sheet([with_boxes(f) for f in middles], [f.id for f in middles], 4, 480))
    print(f"pictures in {checks}")


def save_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
