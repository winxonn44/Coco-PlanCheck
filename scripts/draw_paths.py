"""Draw FlowPilot's six paths and the human-driven path on clip frames. Local use only: don't publish frames."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from plancheck.camera import Fisheye
from plancheck.run_policy import load_clip

CAM, SCALE, HALF = Fisheye(), 2, 0.28


def line(img, xy, colour, width):
    uv = CAM.project(xy[xy[:, 0] > 0.95])  # nearer ground is below the image
    uv = uv[np.isfinite(uv).all(axis=1)]
    if len(uv) > 1:
        pts = np.round((uv + 0.5) * SCALE * 8).astype(np.int32)
        cv2.polylines(img, [pts], False, colour, width, cv2.LINE_AA, shift=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowpilot", type=Path, default=Path("../FlowPilot-main"))
    ap.add_argument("--runs", type=Path, default=Path("runs/policy"))
    ap.add_argument("--shifts", nargs="+", type=float, default=[0])
    ap.add_argument("--clips", nargs="*", default=[""])
    ap.add_argument("--columns", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("runs/paths.png"))
    a = ap.parse_args()
    rows = []
    for f in sorted(a.runs.glob("*.npz")):
        if not f.stem.startswith(tuple(a.clips)):
            continue
        z = np.load(f)
        frames = load_clip(next((a.flowpilot / "mini_data").glob(f.stem + "*")))["frames"]
        for shift in a.shifts:
            i, row = int(np.flatnonzero(z["shift"] == shift)[0]), []
            for j in np.linspace(0, len(z["t"]) - 1, a.columns).astype(int):
                img = cv2.cvtColor(frames[z["t"][j]], cv2.COLOR_RGB2BGR)
                img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
                for m in range(5, 0, -1):
                    line(img, z["plans"][i, j, m, :, :2], (0, 190, 255), 1)
                line(img, z["driven"][j], (80, 255, 80), 3)
                for side in (-HALF, HALF):
                    line(img, z["plans"][i, j, 0, :, :2] + [0, side], (255, 120, 0), 2)
                text = f"{f.stem}  t={z['t'][j] / 20:.1f}s  off route {z['offset'][i, j]:+.1f} m"
                cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                row.append(img)
            rows.append(np.hstack(row))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), np.vstack(rows))


if __name__ == "__main__":
    main()
