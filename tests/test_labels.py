import json

import numpy as np
import pytest

from plancheck.clearance import BLOCKED, UNKNOWN, WALKABLE
from plancheck.labels import load_label, outside_lens, rasterize


def box(name, x0, y0, x1, y1):
    return {"class": name, "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def test_paint_order_ignores_drawing_order():
    m = rasterize([box("unknown", 40, 120, 50, 130), box("blocked", 30, 120, 60, 140), box("walkable", 0, 110, 200, 215)])
    assert m[125, 45] == UNKNOWN and m[135, 35] == BLOCKED and m[200, 100] == WALKABLE and m[50, 50] == BLOCKED


def test_bad_polygons():
    with pytest.raises(ValueError):
        rasterize([box("road", 0, 0, 5, 5)])
    with pytest.raises(ValueError):
        rasterize([{"class": "walkable", "points": [[0, 0], [1, 1]]}])


def test_outside_lens_is_only_the_corners():
    out = outside_lens()
    assert out[215, 0] and out[215, 383] and out[0, 0] and out[0, 383]
    assert not out[:, 60:330].any() and out.mean() < 0.06


def test_finished_label(tmp_path):
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"done": True, "polygons": [box("walkable", 0, 110, 383, 215)]}))
    m = load_label(f)
    assert m[215, 0] == UNKNOWN and m[180, 190] == WALKABLE and m[20, 190] == BLOCKED


def test_unfinished_label_is_refused(tmp_path):
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"done": False, "polygons": []}))
    with pytest.raises(ValueError):
        load_label(f)


def test_untraced_sliver_at_the_bottom_is_unknown(tmp_path):
    f = tmp_path / "a.json"
    shapes = [box("walkable", 100, 110, 200, 195), box("walkable", 201, 110, 280, 150)]
    f.write_text(json.dumps({"done": True, "polygons": shapes}))
    m = load_label(f)
    assert m[210, 150] == UNKNOWN  # stops just short of the bottom
    assert m[210, 250] == BLOCKED  # ends far up: something really is there
