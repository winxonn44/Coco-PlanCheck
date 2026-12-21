"""Does clearance measured through the fisheye survive tilt and mask leaks? Synthetic, known truth.

Each scene is a straight sidewalk with one round obstacle and a fan of six candidate paths in
random rank order. The mask is rendered with the true tilt; the checker assumes zero tilt.
A path is truly bad if a 0.56 m wide robot following it touches anything off the sidewalk.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from plancheck.camera import Fisheye
from plancheck.clearance import clearance_m, ground_grid, path_clearance

HALF_ROBOT = 0.28  # as drawn in FlowPilot's render_clips.py
CAM = Fisheye()
S = np.arange(1.0, 5.01, 0.05)  # nearer ground is below the image
PIXELS = np.stack(np.meshgrid(np.arange(CAM.width), np.arange(CAM.height)), axis=-1).astype(float)


def scene(rng):
    width, offset, angle = rng.uniform(1.4, 3.0), rng.uniform(-0.3, 0.3), rng.uniform(-0.15, 0.15)
    side = rng.choice([-1, 1])
    radius = rng.uniform(0.15, 0.4)
    obstacle = np.array([rng.uniform(1.5, 4.5), side * rng.uniform(0.3, width / 2)])

    def truth(xy):  # signed clearance: distance to the nearest edge, negative once off the sidewalk
        across = -np.sin(angle) * xy[..., 0] + np.cos(angle) * xy[..., 1] - offset
        return np.minimum(width / 2 - np.abs(across), np.hypot(*(xy - obstacle).T).T - radius)

    return truth


def paths(rng):
    k = np.linspace(-0.12, 0.12, 6) + rng.normal(0, 0.01, 6)
    return [np.c_[S, c * S**2 / 2] for c in rng.permutation(k)]


def render(truth, pitch, leak_px):
    cam = Fisheye(pitch_rad=pitch)
    xy = cam.unproject(PIXELS)
    walk = np.nan_to_num(truth(xy), nan=-1.0) > 0
    for _ in range(leak_px):  # the mask spills outwards past the true edge
        p = np.pad(walk, 1)
        walk = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return walk.astype(np.uint8)


def strip_passes(mask, path, half, max_m):
    """The design doc's image check: left edge, centre and right edge all on walkable pixels."""
    p = path[np.hypot(*path.T) <= max_m]
    uv = np.floor(CAM.project(np.concatenate([p + [0, d] for d in (-half, 0, half)])) + 0.5).astype(int)
    ok = CAM.visible(uv)
    return mask[uv[ok, 1], uv[ok, 0]].all()


RULES = ["no check", "strip 0.56 m", "strip 0.76 m", "clear >= 0.28", "fallback widest", "always widest"]
CONDITIONS = [(0, 0), (1, 0), (2, 0), (0, 2), (1, 2), (1, 4)]  # tilt sd in degrees, mask leak in px


def run(job):
    (tilt, leak), n, max_m = job
    rng = np.random.default_rng(0)
    err, goods = [], 0
    tally = {r: np.zeros(4, int) for r in RULES}  # bad pick, stop, good top rejected, good top replaced
    for _ in range(n):
        truth, cands = scene(rng), paths(rng)
        mask = render(truth, np.radians(rng.normal(0, tilt)) if tilt else 0.0, leak)
        grid = ground_grid(mask, CAM)
        clear = clearance_m(grid)
        true = np.array([truth(p[np.hypot(*p.T) <= max_m]).min() for p in cands])
        est = np.array([np.nanmin(path_clearance(p, grid, clear, max_m=max_m)) for p in cands])
        err += list(np.abs(est - true)[true > 0.05])
        bad = true < HALF_ROBOT
        goods += not bad[0]
        strip = {w: np.array([strip_passes(mask, p, w / 2, max_m) for p in cands]) for w in (0.56, 0.76)}
        for r in RULES:
            ok = {"no check": np.ones(6, bool), "strip 0.56 m": strip[0.56], "strip 0.76 m": strip[0.76]}.get(
                r, est >= HALF_ROBOT
            )
            widest = r == "always widest" or (r == "fallback widest" and not ok[0])
            pick = int(np.argmax(np.where(ok, est, -1))) if widest else int(np.argmax(ok))
            stop = not ok.any()
            good = not bad[0]
            tally[r] += [not stop and bad[pick], stop, good and not ok[0], good and (stop or pick != 0)]
    return (tilt, leak), np.median(err), np.percentile(err, 95), goods, tally


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--max-m", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    n = args.scenes
    print(f"{n} scenes, first {args.max_m} m checked; all numbers in %")
    print("rule | chosen path bad | stop | good top path rejected | good top path not used")
    with ProcessPoolExecutor(args.workers) as pool:
        for (tilt, leak), med, p95, goods, tally in pool.map(run, [(c, n, args.max_m) for c in CONDITIONS]):
            print(f"\ntilt sd {tilt} deg, leak {leak} px; clearance error median {med:.3f}, p95 {p95:.3f} m")
            for r, (b, stop, rej, rep) in tally.items():
                print(f"   {r:16s}{100 * b / max(n - stop, 1):6.1f}{100 * stop / n:7.1f}"
                      f"{100 * rej / goods:7.1f}{100 * rep / goods:7.1f}")


if __name__ == "__main__":
    main()
