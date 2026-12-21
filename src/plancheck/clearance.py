"""Clearance along a path, from an image mask, using VoroNav's jump-flooding engine.

The mask has three states. UNKNOWN (unseen ground, people, anything unlabelled) is neither
walkable nor an obstacle: it never adds an edge, and path points on it are not measured.
"""

from __future__ import annotations

import numpy as np
from voronav.maps import boundary_sites
from voronav.vision.bev import bev_cell_centers
from voronav.voronoi import voronoi
from voronav.voronoi.common import distance_sq

from .camera import Fisheye

BLOCKED, WALKABLE, UNKNOWN = 0, 1, 2


def ground_grid(mask, cam: Fisheye, px_per_m=20.0, extent_m=(5.0, 6.0)) -> np.ndarray:
    """Image mask -> ground grid of the same three states. Row 0 is far, column 0 is left."""
    mask = np.asarray(mask)
    if mask.shape != (cam.height, cam.width):
        raise ValueError(f"mask {mask.shape} does not match the camera {cam.height}x{cam.width}")
    uv = cam.project(bev_cell_centers(px_per_m, extent_m))
    ok = cam.visible(uv)
    grid = np.full(ok.shape, UNKNOWN, dtype=np.uint8)
    ij = np.floor(uv[ok] + 0.5).astype(np.intp)
    grid[ok] = mask[ij[:, 1], ij[:, 0]]
    return grid


def clearance_m(grid, px_per_m=20.0) -> np.ndarray:
    """Metres from each cell to the nearest seen blocked cell; 0 on blocked, inf if there is none."""
    blocked = np.asarray(grid) == BLOCKED
    if not blocked.any():
        return np.full(blocked.shape, np.inf)
    sites = boundary_sites(blocked)
    if not sites.any():  # everything is blocked
        return np.zeros(blocked.shape)
    # Centre-to-centre distance overstates the gap to the cell's edge by half a cell.
    d = np.sqrt(distance_sq(voronoi(sites, variant="jfa+2"))) / px_per_m - 0.5 / px_per_m
    return np.where(blocked, 0.0, np.maximum(d, 0.0))


def path_clearance(xy_m, grid, clear, px_per_m=20.0, extent_m=(5.0, 6.0), max_m=3.0) -> np.ndarray:
    """Clearance at each path point; NaN where it is out of range or on UNKNOWN ground."""
    xy = np.asarray(xy_m, dtype=np.float64)
    r = np.floor((extent_m[0] - xy[:, 0]) * px_per_m).astype(int)
    c = np.floor((extent_m[1] / 2 - xy[:, 1]) * px_per_m).astype(int)
    ok = (np.hypot(*xy.T) <= max_m) & (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
    out = np.full(len(xy), np.nan)
    ok[ok] = grid[r[ok], c[ok]] != UNKNOWN
    out[ok] = clear[r[ok], c[ok]]
    return out
