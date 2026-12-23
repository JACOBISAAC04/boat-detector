"""Time one model on the CPU: letterbox, model, NMS and mapping back, for each frame.

    python -m scripts.benchmark --data data/modd --model models/boat_split_b.onnx --name onnx_b

Reading the image file is not counted. It runs with the default threads and with 1 thread.
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.common import dataset_name, home, load_detector, load_frames, load_split, model_settings, safe_output, save_json

WARM_UP = 20  # the first runs are slower, so they are not counted


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def measure(model: Path, class_id: int, threads: int, images: list, runs: int, settings: dict) -> dict:
    cv2.setNumThreads(threads if threads else -1)
    detector = load_detector(model, class_id, threads)
    detect = lambda number: detector.detect(images[number % len(images)], settings["confidence"], settings["iou_threshold"])
    for number in range(WARM_UP):
        detect(number)

    times = []
    cpu_start = time.process_time()
    for number in range(runs):
        start = time.perf_counter()
        detect(number)
        times.append((time.perf_counter() - start) * 1000)
    cpu_seconds = (time.process_time() - cpu_start) / runs
    return {
        "threads": threads or "default", "runs": runs,
        "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
        "cpu_seconds_per_frame": cpu_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--model", type=Path, required=True, help=".onnx or .pt")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--name", required=True)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.splits = args.splits or home("splits", args.data)

    out = safe_output(args.results or home("results", args.data) / "benchmark", args.data) / f"{args.name}.json"
    frames = load_split(args.splits / "split_b" / "test.txt", load_frames(args.data))
    images = [frame.read() for frame in frames[:: max(1, len(frames) // 50)]]
    settings = model_settings()
    # 1 thread goes last, because PyTorch keeps that limit once it is set
    results = [measure(args.model, args.class_id, threads, images, args.runs, settings) for threads in (0, 1)]
    for row in results:
        print(row)
    save_json(out, {
        "dataset": dataset_name(args.data), "model": args.model.name, "cpu": cpu_name(), "logical_cpus": os.cpu_count(),
        "in_docker": Path("/.dockerenv").exists(), "system": platform.platform(), "python": platform.python_version(),
        "image_size": f"{images[0].shape[1]}x{images[0].shape[0]}", "different_images": len(images),
        "includes": "letterbox, model, NMS, mapping back. Not reading the file or drawing.", "results": results,
    })


if __name__ == "__main__":
    main()
