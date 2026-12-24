"""Extra training pictures: COCO photos that contain boats. Only their 'boat' boxes are used, as our one class.

Pick the photos once, and commit the lists (they hold names and boxes, no pictures):
    python -m scripts.coco_boats --pick data/coco/annotations_trainval2017.zip
Download one list and write its YOLO labels. Photos that are already there are skipped:
    python -m scripts.coco_boats --download train --data data/coco

train.json: 1,000 random train2017 photos, added to the TRAIN part of both splits.
val.json:   val2017 photos, never trained on, for the general check (scripts/general_check.py).
"""

import argparse
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from detector.images import decode_image
from scripts.common import ROOT, Frame
from scripts.prepare_data import yolo_lines

LISTS = ROOT / "splits" / "coco"
WANTED = {"train": 1000, "val": 200}
SEED = 0
BOAT = "boat"
URL = "https://s3.amazonaws.com/images.cocodataset.org/{part}2017/{file}"


def pick(contents: dict, wanted: int) -> tuple[list[dict], dict]:
    """Choose random photos with at least one boat box. The same seed always gives the same photos."""
    boat = next(item["id"] for item in contents["categories"] if item["name"] == BOAT)
    boxes, groups = {}, {}
    for item in contents["annotations"]:
        if item["category_id"] != boat:
            continue
        if item["iscrowd"]:  # one box around many boats: not a box for one obstacle
            groups[item["image_id"]] = groups.get(item["image_id"], 0) + 1
            continue
        x, y, width, height = item["bbox"]
        if width > 0 and height > 0:
            boxes.setdefault(item["image_id"], []).append([round(v, 2) for v in (x, y, x + width, y + height)])
    ids = sorted(boxes)
    chosen = sorted(np.random.default_rng(SEED).choice(ids, min(wanted, len(ids)), replace=False).tolist())
    images = {item["id"]: item for item in contents["images"]}
    photos = [
        {"file": images[i]["file_name"], "width": images[i]["width"], "height": images[i]["height"], "boxes": boxes[i]}
        for i in chosen
    ]
    facts = {
        "photos_with_boats": len(ids), "photos": len(photos), "boats": sum(len(photo["boxes"]) for photo in photos),
        "group_boxes_left_out": sum(groups.get(i, 0) for i in chosen),
    }
    return photos, facts


def write_lists(archive: Path) -> None:
    with zipfile.ZipFile(archive) as files:
        for part, wanted in WANTED.items():
            photos, facts = pick(json.loads(files.read(f"annotations/instances_{part}2017.json")), wanted)
            print(part, facts)
            head = json.dumps({"source": f"COCO {part}2017", "seed": SEED, "wanted": wanted, **facts})
            lines = ",\n".join(json.dumps(photo) for photo in photos)  # one photo per line, so changes are easy to see
            LISTS.mkdir(parents=True, exist_ok=True)
            text = head[:-1] + ', "list": [\n' + lines + "\n]}\n"
            (LISTS / f"{part}.json").write_text(text, encoding="utf-8", newline="\n")


def read_list(part: str) -> list[dict]:
    return json.loads((LISTS / f"{part}.json").read_text(encoding="utf-8"))["list"]


def as_frame(part: str, photo: dict, data: Path) -> Frame:
    boxes = np.array(photo["boxes"], float).reshape(-1, 4)
    path = data / part / "images" / photo["file"]
    return Frame(photo["file"], f"COCO {part}2017", 0, path, photo["width"], photo["height"], boxes, [BOAT] * len(boxes))


def fetch(frame: Frame, url: str, tries: int = 4) -> None:
    """Download one photo and check it. The file gets its real name only when it is complete."""
    if frame.path.exists():
        return
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as answer:
                raw = answer.read()
            height, width = decode_image(raw).shape[:2]
            if (width, height) != (frame.width, frame.height):
                raise ValueError(f"{width}x{height} instead of {frame.width}x{frame.height}")
            break
        except Exception as error:
            if attempt == tries:
                raise RuntimeError(f"could not download {url}: {error}") from error
            time.sleep(attempt)
    part_file = frame.path.with_suffix(".part")
    part_file.write_bytes(raw)
    part_file.rename(frame.path)


def download(part: str, data: Path, limit: int | None = None) -> list[Frame]:
    frames = [as_frame(part, photo, data) for photo in read_list(part)[:limit]]
    for folder in ("images", "labels"):
        (data / part / folder).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as pool:
        jobs = [pool.submit(fetch, frame, URL.format(part=part, file=frame.id)) for frame in frames]
        for number, job in enumerate(as_completed(jobs), 1):
            job.result()
            if number % 100 == 0 or number == len(jobs):
                print(f"COCO {part}: {number} of {len(jobs)} photos", flush=True)
    for frame in frames:
        label = data / part / "labels" / f"{frame.path.stem}.txt"
        label.write_text(yolo_lines(frame.boxes, frame.width, frame.height), encoding="utf-8", newline="\n")
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--pick", type=Path, metavar="ZIP", help="COCO's annotations_trainval2017.zip")
    what.add_argument("--download", choices=list(WANTED))
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "coco")
    parser.add_argument("--limit", type=int, help="only the first photos of the list, for a trial")
    args = parser.parse_args()
    if args.pick:
        write_lists(args.pick)
    else:
        download(args.download, args.data, args.limit)


if __name__ == "__main__":
    main()
