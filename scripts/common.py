"""Small helpers shared by the data, scoring and benchmark scripts."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from detector.images import decode_image
from detector.model import Detector

ROOT = Path(__file__).resolve().parent.parent
FAKE_MARK = "FAKE_DATA"  # a file with this name marks a made-up dataset


@dataclass
class Frame:
    id: str  # path inside the dataset, such as "03/images/00012.jpg"
    sequence: str
    index: int  # position in the sequence, from 0
    path: Path
    width: int
    height: int
    boxes: np.ndarray  # N x 4 corners in pixels
    kinds: list[str]  # "large" or "small" for each box
    edge: list | None = None  # MODD2 only: the points of the drawn water line

    def read(self) -> np.ndarray:
        return decode_image(self.path.read_bytes())


def dataset_name(data: Path) -> str:
    """MODD2 has one label file per frame, in ground_truth/. MODD v1 has one gt.mat per sequence."""
    return "MODD2" if any(data.glob("*/ground_truth")) else "MODD"


def home(place: str, data: Path) -> Path:
    """The folder for this dataset's splits, results or pictures. MODD2 gets its own, so the two never mix."""
    return ROOT / place / "modd2" if dataset_name(data) == "MODD2" else ROOT / place


def load_frames(data: Path) -> dict[str, Frame]:
    """Read the annotations.json that prepare_data.py wrote."""
    file = data / "annotations.json"
    if not file.exists():
        raise SystemExit(f"{file} not found. Run: python -m scripts.prepare_data --data {data}")
    frames = {}
    for item in json.loads(file.read_text(encoding="utf-8")):
        boxes = np.array(item.pop("boxes"), dtype=float).reshape(-1, 4)
        frames[item["id"]] = Frame(path=data / item["id"], boxes=boxes, **item)
    return frames


def load_split(file: Path, frames: dict[str, Frame]) -> list[Frame]:
    names = file.read_text(encoding="utf-8").split("\n")
    return [frames[name] for name in names if name]


def safe_output(path: Path, data: Path) -> Path:
    """Refuse to put anything made from fake data where it could be committed."""
    path = path.resolve()
    inside_repo = path.is_relative_to(ROOT) and not path.is_relative_to(ROOT / "data")
    if (data / FAKE_MARK).exists() and inside_repo:
        raise SystemExit(f"This is fake data, so nothing is written to {path}. Choose a folder outside the repo.")
    return path


def save_json(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"saved {path}")


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


def model_settings() -> dict:
    return json.loads((ROOT / "models" / "model.json").read_text(encoding="utf-8"))


class TorchDetector(Detector):
    """The same steps as Detector, but PyTorch runs the model. Used to compare before and after export."""

    def __init__(self, model_path: str, class_ids=(0,), threads: int = 0):
        import torch
        from ultralytics import YOLO

        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        weights = YOLO(model_path)
        self.model = weights.model.float().fuse().eval()
        self.size = weights.overrides["imgsz"]  # the size it was trained at
        self.class_ids = class_ids

    def run(self, numbers: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(numbers))[0][0].numpy()


def load_detector(model: Path, class_id: int, threads: int = 0) -> Detector:
    kind = TorchDetector if model.suffix == ".pt" else Detector
    return kind(str(model), [class_id], threads)


def draw_rectangles(image: np.ndarray, boxes: np.ndarray, colour: tuple, labels: list[str]) -> None:
    """Draw thin labelled boxes on the image itself."""
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = (round(float(value)) for value in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 1)
        cv2.putText(image, label, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA)


def sheet(images: list[np.ndarray], captions: list[str], columns: int, width: int) -> np.ndarray:
    """Put captioned pictures into one grid."""
    height = max(round(image.shape[0] * width / image.shape[1]) for image in images)
    rows = -(-len(images) // columns)
    grid = np.full((rows * (height + 22), columns * width, 3), 255, np.uint8)
    for number, (image, caption) in enumerate(zip(images, captions)):
        top, left = number // columns * (height + 22), number % columns * width
        small = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
        grid[top + 22 : top + 22 + small.shape[0], left : left + width] = small
        cv2.putText(grid, caption, (left + 4, top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return grid
