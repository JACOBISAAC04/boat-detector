"""Pack a prepared dataset into one zip for Google Drive.

    python -m scripts.pack_data --data data/modd2 --out data/modd2_sampled.zip

Only pictures, label files and annotations.json go in, not the downloads they came from.
"""

import argparse
import zipfile
from pathlib import Path

from scripts.common import load_frames, safe_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    out = safe_output(args.out, args.data)
    frames = load_frames(args.data).values()
    folders = sorted({frame.path.parent.parent for frame in frames})
    files = [args.data / "annotations.json"]
    for folder in folders:
        files += sorted(file for file in folder.rglob("*") if file.suffix in {".jpg", ".png", ".bmp", ".mat", ".txt"})

    part = out.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as archive:  # JPEG doesn't shrink further
        for file in files:
            archive.write(file, file.relative_to(args.data).as_posix())
    with zipfile.ZipFile(part) as archive:
        damaged = archive.testzip()
    if damaged:
        raise SystemExit(f"{damaged} is damaged in the new zip. Nothing saved.")
    part.replace(out)
    print(f"{out}: {len(frames)} pictures, {len(files)} files, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
