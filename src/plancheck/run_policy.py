"""Run FlowPilot on recorded clips with an error added to the GPS position or heading; save all six paths.

    python -m plancheck.run_policy --flowpilot ../FlowPilot-main --shifts -10 -5 -2 0 2 5 10

Writes runs/policy/<clip>.npz. `offset` is the robot's total distance from the route (left positive),
error included, because the recorded GPS already sits off the route.
FlowPilot's repo has no licence, so it's imported from your own checkout and never copied here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

THRESHOLD_CLIPS = ("3e025efc", "c7d48ccc")  # everything is tuned on these; the other three are only for reporting
T, H = 20, 80  # frames in, plan steps out (4 s at 20 Hz)
WEIGHTS = "weights/flowpilot-dst-small/flowpilot_dst_fastvit_t12.onnx"


def load_clip(clip: Path) -> dict:
    load = lambda name: np.load(clip / f"{name}.npy")  # noqa: E731
    cap, frames = cv2.VideoCapture(str(clip / "front_fe_384x216.mp4")), []
    while (ok := cap.read())[0]:
        frames.append(cv2.cvtColor(ok[1], cv2.COLOR_BGR2RGB))
    q = load("frame_orientations")  # wxyz
    route = json.loads((clip / "route_full.json").read_text())
    return dict(
        frames=np.stack(frames),
        gps=load("frame_gps"),
        yaw=np.radians(load("frame_yaw_deg")),
        ego=np.stack([load("frame_speeds"), load("frame_angular_velocities")[:, 2]], axis=1),
        odom_xy=load("frame_positions")[:, :2],
        odom_yaw=2 * np.arctan2(q[:, 3], q[:, 0]),
        route=np.array(route.get("geometry", route)["coordinates"])[:, ::-1],
    )


def eval_frames(n: int, count: int) -> np.ndarray:
    """Evenly spaced frames that all have 1 s of past and 4 s of future. Labels use these too."""
    return np.linspace(T - 1, n - H - 1, count).astype(int)


def test_frames(n: int, count=10) -> np.ndarray:
    """The fresh test frames: midway between the 15 labeled ones, thinned evenly. Fixed before any vote existed."""
    old = eval_frames(n, 15)
    mid = (old[:-1] + old[1:]) // 2
    return mid[np.round(np.linspace(0, len(mid) - 1, count)).astype(int)]


test_frames.__test__ = False  # a helper, not a pytest test


def driven_path(c: dict, t: int) -> np.ndarray:
    """The next 4 s a human actually drove, in frame t's ego frame; NaN past the clip's end."""
    d = c["odom_xy"][t + 1 : t + 1 + H] - c["odom_xy"][t]
    co, s = np.cos(c["odom_yaw"][t]), np.sin(c["odom_yaw"][t])
    return np.pad(d @ [[co, -s], [s, co]], ((0, H - len(d)), (0, 0)), constant_values=np.nan)


def add_error(poses: np.ndarray, kind: str, size: float) -> np.ndarray:
    """A constant bias on the reported pose, seen from the newest frame.

    side: metres to the robot's left. ahead: metres forward. yaw: degrees counter-clockwise.
    """
    c, s = np.cos(poses[-1, 2]), np.sin(poses[-1, 2])
    bias = {"side": [-s * size, c * size, 0], "ahead": [c * size, s * size, 0], "yaw": [0, 0, np.radians(size)]}
    return poses + np.array(bias[kind], dtype=float)


def signed_offset(route_xy: np.ndarray, pose) -> float:
    """Distance from the route; positive when the pose is left of the route's direction."""
    a, ab = route_xy[:-1], np.diff(route_xy, axis=0)
    keep = (ab**2).sum(1) > 1e-12
    a, ab = a[keep], ab[keep]
    u = np.clip((((pose[:2] - a) * ab).sum(1)) / (ab**2).sum(1), 0, 1)
    v = pose[:2] - (a + u[:, None] * ab)
    i = int(np.argmin((v**2).sum(1)))
    return float(np.hypot(*v[i]) * np.sign(ab[i, 0] * v[i, 1] - ab[i, 1] * v[i, 0]))


def run_clip(job) -> str:
    clip, flowpilot, weights, kind, shifts, n_frames, threads, out, fresh = job
    sys.path.insert(0, str(flowpilot))
    import onnxruntime as ort
    from flowpilot import FlowPilotNavigator, Route, RouteGoal

    nav = FlowPilotNavigator(str(weights), device="cpu")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    nav._session = ort.InferenceSession(str(weights), opts, providers=["CPUExecutionProvider"])

    c = load_clip(clip)
    ts = test_frames(len(c["frames"])) if fresh else eval_frames(len(c["frames"]), n_frames)
    plans = np.zeros((len(shifts), len(ts), 6, H, 5), np.float32)
    scores, offset = np.zeros(plans.shape[:3], np.float32), np.zeros(plans.shape[:2])
    t0 = time.perf_counter()
    for i, shift in enumerate(shifts):
        route = Route.from_gps(c["route"])  # a fresh one: Route remembers the last progress
        poses = np.array([route.pose_from_gps(g, y) for g, y in zip(c["gps"], c["yaw"])])
        # Start from the true place on the route, as a robot that drifted on the way would. From a
        # shifted start the tracker can lock on to another street (155 m away on clip 0973fd34).
        route.update_progress(poses[ts[0], :2])
        for j, t in enumerate(ts):
            w = slice(t - T + 1, t + 1)
            obs = c["frames"][w].transpose(0, 3, 1, 2)[None] / np.float32(255)
            moved = add_error(poses[w], kind, shift)
            p, s = nav.inference_trajectory(obs, RouteGoal(route, moved), c["ego"][w][None])
            plans[i, j], scores[i, j] = p[0], s[0]
            offset[i, j] = signed_offset(route.points, moved[-1])
    sec = (time.perf_counter() - t0) / (len(shifts) * len(ts))
    driven = np.stack([driven_path(c, t) for t in ts])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{clip.name[:8]}.npz", t=ts, shift=np.array(shifts), offset=offset, plans=plans,
             scores=scores, driven=driven)
    k = list(shifts).index(0) if 0 in shifts else 0
    ade = np.linalg.norm(plans[k, :, 0, :, :2] - driven, axis=-1).mean()
    return f"{clip.name[:8]}  {sec:.2f} s/call  top-path ADE at shift {shifts[k]:g}: {ade:.2f} m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowpilot", type=Path, default=Path("../FlowPilot-main"))
    ap.add_argument("--weights", type=Path, default=Path(WEIGHTS))
    ap.add_argument("--clips", nargs="*", help="first characters of clip names; default all")
    ap.add_argument("--kind", choices=["side", "ahead", "yaw"], default="side")
    ap.add_argument("--shifts", nargs="+", type=float, default=[-10, -5, -2, 0, 2, 5, 10])
    ap.add_argument("--frames", type=int, default=15, help="evenly spaced frames per clip")
    ap.add_argument("--test-set", action="store_true", help="the fresh test frames instead (docs/TEMPORAL_PLAN.md)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="per worker")
    ap.add_argument("--out", type=Path, default=Path("runs/policy"))
    a = ap.parse_args()
    clips = sorted(p for p in (a.flowpilot / "mini_data").iterdir() if p.is_dir())
    if a.clips:
        clips = [p for p in clips if p.name.startswith(tuple(a.clips))]
    if not clips:
        raise SystemExit("no matching clips")
    jobs = [(p, a.flowpilot, a.weights, a.kind, a.shifts, a.frames, a.threads, a.out, a.test_set) for p in clips]
    with ProcessPoolExecutor(a.workers) as pool:
        for line in pool.map(run_clip, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
