"""Read the label files of MODD (gt.mat) and MODD2 (one .mat per frame).

We had not seen a real MODD gt.mat when this was written. It accepts the likely layouts,
and stops with a description of the file if it meets anything else, instead of guessing.
The MODD2 part was written after reading real files and the authors' own MATLAB code.
"""

from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

KINDS = {"large": "largeobjects", "small": "smallobjects"}


class UnknownLayout(ValueError):
    pass


def read_ground_truth(path: Path) -> dict[str, list[np.ndarray]]:
    """Return, for "large" and "small", one N x 4 array of raw boxes per frame."""
    contents = {name: value for name, value in loadmat(path).items() if not name.startswith("__")}
    result = {}
    for kind, field in KINDS.items():
        cells = find_field(contents, field)
        if cells is None:
            raise UnknownLayout(f"{path}: no '{field}' found.\n{describe(contents)}")
        if cells.dtype != object:
            raise UnknownLayout(f"{path}: '{field}' is not a list with one entry per frame.\n{describe(contents)}")
        result[kind] = []
        for number, cell in enumerate(cells.ravel()):
            try:
                result[kind].append(to_boxes(cell))
            except UnknownLayout as error:
                raise UnknownLayout(f"{path}: '{field}', entry {number + 1}: {error}") from error
    if len(result["large"]) != len(result["small"]):
        raise UnknownLayout(f"{path}: large and small lists have different lengths.\n{describe(contents)}")
    return result


def read_modd2_frame(path: Path, width: int, height: int) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return one frame's boxes, "large" or "small" for each, and the water line.

    The boxes are N x 4 corners, still counted from 1. The line is M x 2 points, counted from 0.
    """
    contents = {name: value for name, value in loadmat(path).items() if not name.startswith("__")}
    obstacles, edge = find_field(contents, "obstacles"), find_field(contents, "sea_edge")
    if obstacles is None or edge is None or edge.ndim != 2 or edge.shape[1] != 2:
        raise UnknownLayout(f"{path}: expected obstacles and sea_edge.\n{describe(contents)}")
    boxes = to_boxes(obstacles).copy()
    boxes[:, 2:] += boxes[:, :2]  # MODD2 stores x, y, width, height
    edge = edge.astype(float)
    edge = edge[np.isfinite(edge).all(axis=1)]  # some points are missing (NaN)
    edge = np.clip(edge, [1, -np.inf], [width, height]) - 1
    above = above_water(edge, width, height)
    return boxes, ["large" if touches(box, above) else "small" for box in boxes], edge


def above_water(edge: np.ndarray, width: int, height: int) -> np.ndarray:
    """A picture with 1 for everything above the drawn water line, made the way the authors make it."""
    line = np.round(edge).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.vstack([[0, 0], line, [width - 1, 0]]).astype(np.int32)], 1)
    cv2.polylines(mask, [line], False, 0)  # the line itself is water
    return mask


def touches(box: np.ndarray, mask: np.ndarray) -> bool:
    height, width = mask.shape
    x1, y1, x2, y2 = (np.clip(box.round(), 1, [width, height, width, height]) - 1).astype(int)
    return bool(mask[y1 : y2 + 1, x1 : x2 + 1].any())


def find_field(contents: dict, field: str) -> np.ndarray | None:
    """Look for the field at the top level, then inside MATLAB structs."""
    if field in contents:
        return contents[field]
    for value in contents.values():
        if not isinstance(value, np.ndarray) or value.dtype.names is None:
            continue
        if field in value.dtype.names:
            found = value[field]
            # One struct holding a list: unwrap it. Many structs: already one entry per frame.
            return found.flat[0] if value.size == 1 else found
        if value.size == 1:
            inner = find_field({name: value[name].flat[0] for name in value.dtype.names}, field)
            if inner is not None:
                return inner
    return None


def to_boxes(cell: np.ndarray) -> np.ndarray:
    """Turn one frame's entry into N x 4 numbers. Empty and single-box entries come in odd shapes."""
    cell = np.asarray(cell)
    if cell.size == 0:
        return np.zeros((0, 4))
    if cell.dtype == object:  # a list inside a list
        return np.concatenate([to_boxes(inner) for inner in cell.ravel()])
    if cell.dtype.names is not None or not np.issubdtype(cell.dtype, np.number):
        raise UnknownLayout(f"expected numbers, found {cell.dtype}")
    if cell.size == 4:  # one box, stored as a row or a column
        return cell.reshape(1, 4).astype(float)
    if cell.ndim == 2 and cell.shape[1] == 4:
        return cell.astype(float)
    raise UnknownLayout(f"expected N x 4 numbers, found shape {cell.shape}")


def describe(value: object, name: str = "file", depth: int = 0) -> str:
    """A readable outline of what is inside a .mat file."""
    indent = "  " * depth
    if isinstance(value, dict):
        return "\n".join([f"{indent}{name}:"] + [describe(v, k, depth + 1) for k, v in value.items()])
    line = f"{indent}{name}: shape {value.shape}, type {value.dtype if value.dtype.names is None else 'struct'}"
    if value.size == 0 or depth > 4:
        return line
    if value.dtype.names is not None:
        first = value.flat[0]
        return "\n".join([line] + [describe(np.asarray(first[n]), n, depth + 1) for n in value.dtype.names])
    if value.dtype == object:
        shapes = sorted({np.asarray(item).shape for item in value.ravel()})
        return f"{line}, entry shapes {shapes[:8]}\n" + describe(np.asarray(value.flat[0]), "first entry", depth + 1)
    return f"{line}, starts with {value.ravel()[:4].tolist()}"
