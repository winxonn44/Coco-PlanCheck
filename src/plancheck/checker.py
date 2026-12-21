"""Check FlowPilot's ranked paths against a walkable-ground mask and choose one, or stop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Fisheye
from .clearance import BLOCKED, UNKNOWN, WALKABLE, clearance_m, ground_grid, path_clearance

HALF_WIDTH = 0.28  # metres, as drawn in FlowPilot's render_clips.py
STOP = -1
SHORT_M = 1.2  # a path that ends nearer than this barely reaches the first visible ground


@dataclass(frozen=True)
class Ground:
    grid: np.ndarray
    signed: np.ndarray  # metres to the edge: positive on walkable ground, negative off it


def read_ground(mask, cam: Fisheye) -> Ground:
    grid = ground_grid(mask, cam)
    swapped = np.where(grid == BLOCKED, WALKABLE, np.where(grid == WALKABLE, BLOCKED, grid))
    return Ground(grid, clearance_m(grid) - np.where(grid == BLOCKED, clearance_m(swapped), 0.0))


def margins(plans, ground: Ground, max_m=3.0, min_points=5) -> np.ndarray:
    """Per path: the least room between the robot's side and the edge, in metres.

    Negative means part of the robot is off walkable ground. NaN means too little of the path could
    be checked, which is never the same as safe.
    """
    plans = np.asarray(plans)
    if plans.ndim != 3 or plans.shape[-1] < 2:
        raise ValueError(f"plans must be (paths, steps, 2+), got {plans.shape}")
    out = np.full(len(plans), np.nan)
    for i, p in enumerate(plans):
        c = path_clearance(p[:, :2], ground.grid, ground.signed, max_m=max_m)
        if np.isfinite(c).sum() >= min_points or np.isinf(c).any():
            out[i] = np.nanmin(c) - HALF_WIDTH
    return out


def strip_margins(plans, mask, max_m=3.0, min_points=5, cam=Fisheye()) -> np.ndarray:
    """The simpler image check, per path: +1 if both sides and the centre of the robot stay on walkable
    pixels, -1 if any touches a blocked one, NaN if too little of the path is visible."""
    plans, mask = np.asarray(plans, dtype=float), np.asarray(mask)
    out = np.full(len(plans), np.nan)
    for i, p in enumerate(plans[..., :2]):
        step = np.gradient(p, axis=0)
        normal = np.c_[-step[:, 1], step[:, 0]] / np.maximum(np.hypot(*step.T), 1e-9)[:, None]
        near = np.hypot(*p.T) <= max_m
        lines = np.stack([p[near] + d * normal[near] for d in (0.0, -HALF_WIDTH, HALF_WIDTH)])
        uv = cam.project(lines)
        ok = cam.visible(uv)
        seen = np.full(ok.shape, UNKNOWN, np.uint8)
        ij = np.floor(uv[ok] + 0.5).astype(np.intp)
        seen[ok] = mask[ij[:, 1], ij[:, 0]]
        if (seen[0] != UNKNOWN).sum() >= min_points:
            out[i] = -1.0 if (seen == BLOCKED).any() else 1.0
    return out


def is_short(plans) -> np.ndarray:
    """Per path: True if the robot plans to stop, or nearly so, within the 4 s."""
    xy = np.asarray(plans)[..., :2]
    return np.hypot(xy[..., 0], xy[..., 1]).max(axis=-1) < SHORT_M


def choose(margin: np.ndarray, rule="widest", need=0.0, short=None) -> int:
    """Index of the path to drive, or STOP. `margin` is in rank order, best first.

    A passing top path is always kept. Otherwise "widest" takes the passing path with the most room
    and "next" takes the best-ranked one that passes. If the policy itself wants to stop (`short`),
    that's kept too: a safety check must never turn a stop into a move.
    """
    if short is not None and short[0]:
        return 0
    ok = np.nan_to_num(margin, nan=-np.inf) >= need
    if ok[0]:
        return 0
    if not ok.any():
        return STOP
    if rule == "next":
        return int(np.argmax(ok))
    if rule == "widest":
        return int(np.argmax(np.where(ok, margin, -np.inf)))
    raise ValueError(f"unknown rule {rule!r}")
