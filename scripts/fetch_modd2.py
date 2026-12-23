"""Download the part of MODD2 we use: every 4th labelled frame of the left camera.

    python -m scripts.fetch_modd2 --data data/modd2

The full video zip is 6 GB. A zip keeps its index at the end, and the server can send any
part of a file, so we read the index and then ask only for the pictures we need.
Run it again after an interruption: finished files are skipped.
"""

import argparse
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from remotezip import RemoteZip

from scripts.make_splits import EVERY

SITE = "https://data.vicos.si/borja/modd2_dataset/"
WORKERS = 6
own = threading.local()  # each worker keeps its own connection open, which was about 13 times faster


def choose(names: list[str]) -> list[tuple[str, int, str]]:
    """Return (sequence, position in the sequence, frame name) for every 4th label file."""
    sequences = {}
    for name in names:
        if name.endswith("L.mat"):
            _, sequence, _, file = name.split("/")
            sequences.setdefault(sequence, []).append(Path(file).stem)
    return [
        (sequence, position, frame)
        for sequence, frames in sorted(sequences.items())
        for position, frame in enumerate(sorted(frames))
        if position % EVERY == 0
    ]


def write(path: Path, content: bytes) -> None:
    """Write under another name first, so that a half-written file is never mistaken for a finished one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(content)
    part.replace(path)


def fetch_image(data: Path, sequence: str, frame: str) -> None:
    target = data / sequence / "images" / f"{frame}.jpg"
    if target.exists():
        return
    if not hasattr(own, "video"):
        own.video = RemoteZip(SITE + "MODD2_video_data.zip", session=requests.Session(), timeout=60)
    write(target, own.video.read(f"video_data/{sequence}/frames/{frame}.jpg"))  # read() also checks for damage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="where to put MODD2")
    args = parser.parse_args()

    labels = args.data / "MODD2_annotations_v2.zip"
    if not labels.exists():
        with urllib.request.urlopen(SITE + labels.name, timeout=60) as reply:
            write(labels, reply.read())

    with zipfile.ZipFile(labels) as archive:
        chosen = choose(archive.namelist())
        for sequence, _, frame in chosen:
            content = archive.read(f"annotations_v2_redone/{sequence}/ground_truth/{frame}.mat")
            write(args.data / sequence / "ground_truth" / f"{frame}.mat", content)
    print(f"{len(chosen)} frames chosen", flush=True)

    missing = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [(sequence, frame, pool.submit(fetch_image, args.data, sequence, frame)) for sequence, _, frame in chosen]
        for number, (sequence, frame, job) in enumerate(jobs, 1):
            try:
                job.result()
            except Exception as error:
                missing.append(f"{sequence}/{frame}: {error!r}")
            if number % 250 == 0:
                print(number, "done", flush=True)
    if missing:
        raise SystemExit(f"{len(missing)} pictures failed, run this again:\n" + "\n".join(missing[:10]))
    size = sum(file.stat().st_size for file in args.data.rglob("*.jpg"))
    print(f"finished: {len(chosen)} pictures, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
