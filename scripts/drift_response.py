"""How far does a GPS or heading error move FlowPilot's top path? Needs no labels.

Same frames, same video: only the reported pose changes. Positive moves are to the left.
"""

import argparse
from pathlib import Path

import numpy as np


def left_at(path, dist):
    """Sideways position (m) where the path first gets `dist` metres from the robot; NaN if never."""
    r = np.hypot(path[:, 0], path[:, 1])
    i = int(np.argmax(r >= dist))
    return path[i, 1] if r[i] >= dist else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/policy"))
    a = ap.parse_args()
    for dist in (3.0, 5.0):
        print(f"\nTop path's sideways move at {dist:g} m, vs no shift: median (largest size) in m")
        pooled, moved = [], []
        for f in sorted(a.runs.glob("*.npz")):
            z = np.load(f)
            y = np.array([[left_at(p, dist) for p in row] for row in z["plans"][:, :, 0, :, :2]])
            d = y - y[list(z["shift"]).index(0)]
            if not pooled:
                print("clip      n   offset0 " + "".join(f"{s:>+14g}" for s in z["shift"]))
            n = int(np.isfinite(d).all(axis=0).sum())
            base = np.median(z["offset"][list(z["shift"]).index(0)])
            cells = "".join(f"{np.nanmedian(r):>+7.2f} ({np.nanmax(np.abs(r)):.2f})" for r in d)
            print(f"{f.stem} {n:3d} {base:+7.1f}  {cells}")
            pooled.append(np.nanmedian(d, axis=1))
            moved.append([100 * np.mean(np.abs(r[np.isfinite(r)]) > 0.3) for r in d])
        print("median of clips      " + "".join(f"{v:>+7.2f}       " for v in np.median(pooled, axis=0)))
        print("moved > 0.3 m, % of frames, mean of clips " + " ".join(f"{v:.0f}" for v in np.mean(moved, axis=0)))
    print("\nGap to the human-driven path (top path, mean over 4 s, m), and spread of the six paths' ends (m)")
    for f in sorted(a.runs.glob("*.npz")):
        z = np.load(f)
        p = z["plans"][..., :2]
        ade = np.linalg.norm(p[:, :, 0] - z["driven"], axis=-1).mean(axis=(1, 2))
        best = np.linalg.norm(p - z["driven"][None, :, None], axis=-1).mean(-1).min(-1).mean(-1)
        spread = np.linalg.norm(p[..., -1, :] - p[..., :1, -1, :], axis=-1).max(-1).mean(-1)
        print(f.stem, " ADE", np.round(ade, 2), " best of 6", np.round(best, 2), " spread", np.round(spread, 2))


if __name__ == "__main__":
    main()
