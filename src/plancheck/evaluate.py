"""Score masks and the checker on the hand-labeled robot frames. Rules: docs/EVAL_PLAN.md."""

from __future__ import annotations

import numpy as np

from .camera import Fisheye
from .checker import STOP, choose, margins, read_ground, strip_margins
from .clearance import BLOCKED, UNKNOWN, WALKABLE
from .labels import outside_lens
from .run_policy import THRESHOLD_CLIPS as THRESHOLD_CLIPS

THRESHOLDS = np.round(np.arange(0.30, 0.951, 0.05), 2)
MAX_M = 3.0
RULES = {"strip": (strip_margins, "next"), "clearance, next": (margins, "next"), "clearance, widest": (margins, "widest")}


def to_mask(walkable) -> np.ndarray:
    """Boolean walkable image -> three-state mask, with the lens's black corners unknown."""
    mask = np.where(walkable, WALKABLE, BLOCKED).astype(np.uint8)
    mask[outside_lens()] = UNKNOWN
    return mask


def iou(mask, label) -> tuple[int, int]:
    """Walkable intersection and union over the pixels the label knows."""
    keep = label != UNKNOWN
    p, w = (mask == WALKABLE) & keep, (label == WALKABLE) & keep
    return (p & w).sum(), (p | w).sum()


def all_margins(plans, masks, kind=margins) -> np.ndarray:
    """plans [conditions, frames, paths, steps, 2+], one mask per frame -> [conditions, frames, paths]."""
    cam = Fisheye()
    seen = [read_ground(m, cam) for m in masks] if kind is margins else masks
    return np.array([[kind(p, s, max_m=MAX_M) for p, s in zip(row, seen)] for row in plans])


def rejects(m) -> np.ndarray:
    """A path that can't be judged counts as rejected."""
    return ~(np.nan_to_num(m, nan=-np.inf) >= 0)


def balanced(truth, model) -> float:
    """Balanced accuracy at telling off paths from fine ones, over paths the labels can judge."""
    ok = ~np.isnan(truth)
    bad, rej = truth[ok] < 0, rejects(model[ok])
    return (rej[bad].mean() + (~rej[~bad]).mean()) / 2


def drive(truth, margin, short, rule) -> tuple[np.ndarray, np.ndarray]:
    """Per condition and frame: is the path finally driven off, and did the checker stop?"""
    pick = np.array([[choose(m, rule, short=s) for m, s in zip(a, b)] for a, b in zip(margin, short)])
    driven = np.take_along_axis(truth, np.maximum(pick, 0)[..., None], -1)[..., 0]
    return (driven < 0) & (pick != STOP), pick == STOP
