"""Run the detector on every frame of a short clip and write an annotated copy."""

import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from detector.draw import draw_boxes
from detector.model import Detector

MAX_SECONDS = 20
SPARE_SECONDS = 0.25  # phones often cut a "20 second" clip slightly long
MAX_FRAMES = 1250  # a little over 20 s at 60 frames per second
MAX_PIXELS = 3840 * 2160
# Real video files only. Playlist formats are left out because they can point at other files.
FORMATS = "mov,mp4,matroska,webm,avi,mpegts"


class BadClip(ValueError):
    pass


class UnsupportedClip(BadClip):
    pass


def annotate_clip(
    data: bytes, detector: Detector, confidence: float, iou_threshold: float, draw: bool = True
) -> tuple[float, list[tuple[np.ndarray, np.ndarray]], bytes]:
    """Return frames per second, (boxes, scores) for every frame, and the finished mp4."""
    # The folder and everything in it is deleted when this block ends, even after an error
    with tempfile.TemporaryDirectory(prefix="clip-") as folder:
        source, target = Path(folder, "source"), Path(folder, "result.mp4")
        source.write_bytes(data)
        fps = check_clip(source)

        results = []
        encoder = None
        try:
            for frame in read_frames(source):
                boxes, scores = detector.detect(frame, confidence, iou_threshold)
                results.append((boxes, scores))
                if encoder is None:
                    encoder = start_encoder(target, frame.shape[1], frame.shape[0], fps)
                picture = draw_boxes(frame, boxes, scores) if draw else frame
                encoder.stdin.write(picture.tobytes())
            if encoder is None:
                raise BadClip("The video is damaged and could not be read.")
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg could not write the finished clip")
        finally:
            if encoder is not None and encoder.poll() is None:
                encoder.kill()
                encoder.wait()
        return fps, results, target.read_bytes()


def check_clip(path: Path) -> float:
    """Check that this is a video of an allowed length, and return its frames per second."""
    command = [
        "ffprobe", "-v", "error", "-format_whitelist", FORMATS, "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,dts_time", "-of", "csv=p=0", str(path),
    ]
    try:
        probe = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        raise BadClip("The video could not be read in time.") from error

    # Count real frame times, because the length written in a file's header can be missing or wrong
    times = []
    for line in probe.stdout.splitlines():
        known = [value for value in line.split(",") if value not in ("", "N/A")]
        if known:
            times.append(float(known[0]))
    if len(times) < 2 or max(times) <= min(times):
        raise UnsupportedClip(
            "This is not a video we can read, or it is damaged. Send an MP4, MOV, WebM, MKV or AVI."
        )

    fps = (len(times) - 1) / (max(times) - min(times))
    seconds = len(times) / fps
    if seconds > MAX_SECONDS + SPARE_SECONDS:
        raise BadClip(f"The clip is {seconds:.1f} s long. The limit is {MAX_SECONDS} s.")
    if len(times) > MAX_FRAMES:
        raise BadClip(f"The clip has {len(times)} frames. The limit is {MAX_FRAMES}.")
    return fps


def read_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield each frame, turned the right way up (OpenCV applies the phone's rotation)."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    first_shape = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            first_shape = first_shape or frame.shape
            if frame.shape != first_shape:
                raise BadClip("The video changes size partway through.")
            if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
                raise BadClip("The video is larger than 4K (3840 x 2160).")
            yield frame
    finally:
        capture.release()


def start_encoder(path: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    """Start ffmpeg, which takes raw frames on stdin and writes an mp4 that browsers can play."""
    command = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
        # yuv420p needs an even width and height, so odd sizes get one extra pixel
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)
