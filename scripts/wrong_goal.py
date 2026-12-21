"""What does a wrong-direction goal do to FlowPilot's six paths? Needs no labels.

The reported heading is wrong, which turns the route around the robot as if it were on the wrong
street. A positive (counter-clockwise) heading error swings the goal to the robot's right. "Normal" is the top path with
the right goal. A path is "off" when it's more than 0.3 m from normal at 3 m, or never gets that far.
"""

import argparse
from pathlib import Path

import numpy as np
from drift_response import left_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/wrong_goal"))
    ap.add_argument("--dist", type=float, default=3.0)
    a = ap.parse_args()
    files, rows = sorted(a.runs.glob("*.npz")), []
    for f in files:
        z = np.load(f)
        p = z["plans"][..., :2]
        y = np.array([[[left_at(m, a.dist) for m in t] for t in s] for s in p])  # error, frame, path
        normal = y[list(z["shift"]).index(0), :, 0]
        use = np.isfinite(normal)
        off = ~(np.abs(y - normal[None, :, None]) <= 0.3)[:, use]  # NaN counts as off
        short = ~np.isfinite(y[:, use, 0])
        top, every = off[..., 0], off.all(axis=-1)
        rows.append(np.stack([top.mean(1), short.mean(1), every.mean(1)]) * 100)
        print(f"{f.stem}  n={use.sum():2d}  top path off %: " + " ".join(f"{v:4.0f}" for v in rows[-1][0]))
    m = np.mean(rows, axis=0)
    print("\nHeading error, deg (+90 = goal to right)" + " ".join(f"{s:>5g}" for s in z["shift"]))
    for name, v in zip(("top path off, %", "  of which too short to reach 3 m, %", "all six paths off, %"), m):
        print(f"{name:40s}" + " ".join(f"{x:5.0f}" for x in v))
    print("Means over clips, so each clip counts once.")


if __name__ == "__main__":
    main()
