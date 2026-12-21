import numpy as np
import pytest

from plancheck.camera import Fisheye
from plancheck.clearance import BLOCKED, UNKNOWN, WALKABLE, clearance_m, ground_grid, path_clearance

CAM = Fisheye()


def sidewalk(left, right, cam=CAM):
    """Image mask of a straight sidewalk between y = -right and y = left."""
    v, u = np.mgrid[: cam.height, : cam.width]
    y = cam.unproject(np.stack([u, v], axis=-1).astype(float))[..., 1]
    mask = np.where((y < left) & (y > -right), WALKABLE, BLOCKED).astype(np.uint8)
    mask[np.isnan(y)] = BLOCKED
    return mask


def measure(mask, y, max_m=3.0):
    grid = ground_grid(mask, CAM)
    x = np.arange(0.8, 5, 0.1)
    return path_clearance(np.c_[x, np.full_like(x, y)], grid, clearance_m(grid), max_m=max_m)


@pytest.mark.parametrize("y,want", [(0.0, 1.0), (0.5, 0.5), (-0.5, 1.0)])
def test_straight_sidewalk(y, want):
    got = measure(sidewalk(left=1.0, right=1.5), y)
    got = got[~np.isnan(got)]
    assert len(got) > 15
    assert np.abs(got - want).max() < 0.1


def test_beyond_range_is_not_measured():
    assert np.isnan(measure(sidewalk(1, 1), 0.0, max_m=2.0)[-10:]).all()


def test_unknown_is_not_an_obstacle():
    grid = np.full((100, 120), WALKABLE, np.uint8)
    grid[:, 40] = UNKNOWN
    assert np.isinf(clearance_m(grid)).all()
    xy = np.array([[2.0, 3.0 - 40.5 / 20]])
    assert np.isnan(path_clearance(xy, grid, clearance_m(grid))).all()


def test_all_blocked_is_zero():
    assert (clearance_m(np.zeros((100, 120), np.uint8)) == 0).all()


def test_wrong_mask_size():
    with pytest.raises(ValueError):
        ground_grid(np.ones((10, 10), np.uint8), CAM)
