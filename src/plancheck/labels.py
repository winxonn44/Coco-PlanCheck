"""Hand labels: polygons in image pixels -> three-state masks (see docs/LABELING.md).

labels/<clip>_<frame>.json holds {"done": bool, "polygons": [{"class": name, "points": [[u, v], ...]}]}.
Everything starts as blocked; polygons are painted walkable first, then blocked, then unknown.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .clearance import BLOCKED, UNKNOWN, WALKABLE

PAINT_ORDER = [("walkable", WALKABLE), ("blocked", BLOCKED), ("unknown", UNKNOWN)]


def rasterize(polygons: list[dict], height=216, width=384) -> np.ndarray:
    known = {name for name, _ in PAINT_ORDER}
    for p in polygons:
        if p["class"] not in known:
            raise ValueError(f"unknown class {p['class']!r}")
        if len(p["points"]) < 3:
            raise ValueError("a polygon needs at least 3 points")
    mask = np.full((height, width), BLOCKED, np.uint8)
    for name, value in PAINT_ORDER:
        for p in polygons:
            if p["class"] == name:
                cv2.fillPoly(mask, [np.round(np.array(p["points"])).astype(np.int32)], int(value))
    return mask


def outside_lens(height=216, width=384, margin=4) -> np.ndarray:
    """True in the black corners the lens never sees.

    Two arcs read off the five clips at 384 x 216. A brightness test fails: lens flare lights up the
    corners in some clips, and the night clip is dark everywhere.
    """
    v, u = np.mgrid[:height, :width]
    half = np.sqrt(220.0**2 - (v - 108.0) ** 2)
    return (u < 217 - half + margin) | (u > 174 + half - margin)


def load_label(path: Path) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    if not data.get("done"):
        raise ValueError(f"{path} is not marked done")
    mask = rasterize(data["polygons"])
    mask[outside_lens()] = UNKNOWN
    # Shapes often stop just above the image's bottom edge. Where one ends in the last 40 rows (nearer
    # than about 1.4 m), the sliver below it is ground nobody traced, not ground known to be blocked.
    rows = np.arange(mask.shape[0])[:, None]
    lowest = np.where(mask == WALKABLE, rows, -1).max(axis=0)
    mask[(lowest >= 175) & (rows > lowest)] = UNKNOWN
    return mask
