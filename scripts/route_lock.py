"""How often does FlowPilot's route tracker start on the wrong part of the route? No model needed.

`Route.update_progress` picks the nearest route point the first time it's called, then only searches
nearby. This starts it from every 5 m of the five recorded routes with a GPS error in 12 directions.
"Wrong" means the goal it gives points more than 60 degrees away from the goal with perfect GPS.
The fix tried here: at the start, consider only points where the route runs the way the robot faces.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from plancheck.run_policy import load_clip


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowpilot", type=Path, default=Path("../FlowPilot-main"))
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--yaw-noise", type=float, default=20.0, help="compass error sd, degrees")
    a = ap.parse_args()
    sys.path.insert(0, str(a.flowpilot))
    from flowpilot import Route

    rng, radii = np.random.default_rng(0), (2, 5, 10, 15)
    print("GPS error  " + "".join(f"{r:>9d} m" for r in radii) + "    % of starts with a wrong goal")
    totals = {"nearest": [], "facing": []}
    for clip in sorted(p for p in (a.flowpilot / "mini_data").iterdir() if p.is_dir()):
        route = Route.from_gps(load_clip(clip)["route"])
        pts, arc = route.points, route.arc
        ahead = np.array([route.point_at(s + 1) for s in arc]) - np.array([route.point_at(s - 1) for s in arc])
        tangent = np.arctan2(ahead[:, 1], ahead[:, 0])
        starts = [int(np.searchsorted(arc, s)) for s in np.arange(1, arc[-1] - 25, a.step)]
        wrong = {k: np.zeros(len(radii)) for k in totals}
        for i in starts:
            goal = route.point_at(arc[i] + 20) - pts[i]
            want = np.arctan2(goal[1], goal[0])
            for j, r in enumerate(radii):
                for phi in np.arange(12) * np.pi / 6:
                    at = pts[i] + r * np.array([np.cos(phi), np.sin(phi)])
                    route.reset()
                    got = {"nearest": route.update_progress(at)}
                    yaw = tangent[i] + np.radians(rng.normal(0, a.yaw_noise))
                    ok = np.flatnonzero(np.abs(wrap(tangent - yaw)) < np.pi / 3)
                    ok = ok if len(ok) else np.arange(len(pts))
                    got["facing"] = arc[ok[np.argmin(((pts[ok] - at) ** 2).sum(1))]]
                    for k, s in got.items():
                        g = route.point_at(s + 20) - at
                        wrong[k][j] += abs(wrap(np.arctan2(g[1], g[0]) - want)) > np.pi / 3
        n = len(starts) * 12
        for k, w in wrong.items():
            totals[k].append((w, n))
            print(f"{clip.name[:8]} {k:8s}" + "".join(f"{100 * x / n:9.1f}  " for x in w) + f"  ({arc[-1]:.0f} m route)")
    for k, v in totals.items():
        print(f"all      {k:8s}" + "".join(f"{100 * x:9.1f}  " for x in sum(w for w, _ in v) / sum(n for _, n in v)))


if __name__ == "__main__":
    main()
