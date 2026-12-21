"""Export saved frames for the C++ checker, with the choices Python makes, to runs/ros/<name>.bin and .npz.

Sets: the trained model's masks, SAM 2's and the hand labels, each with every saved FlowPilot run (8 goal
directions and 7 GPS shifts), plus random masks and paths that try to catch a difference.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from make_results import PICK, load, sam_labeled

from plancheck.camera import Fisheye
from plancheck.checker import choose, is_short, margins, read_ground
from plancheck.evaluate import to_mask

MODEL, THRESHOLD = Path("runs/bruinml/round2/harsh_mix_s0"), 0.30  # threshold as chosen in docs/TABLE.md
OUT = Path("runs/ros")


def python_answer(job):
    mask, plans = job
    m = margins(plans, read_ground(mask, Fisheye()))
    return choose(m, short=is_short(plans)), m


def random_jobs(n=400):
    """Blotchy, striped, speckled and one-value masks, with straight, curved, stopped and reversing paths."""
    rng, jobs = np.random.default_rng(0), []
    for i in range(n):
        if i % 4 == 0:
            mask = rng.integers(0, 3, (216 // 8, 384 // 8)).repeat(8, 0).repeat(8, 1)
        elif i % 4 == 1:
            mask = (rng.random((216, 384)) > rng.uniform(0, 0.02)).astype(int)
        elif i % 4 == 2:
            mask = np.full((216, 384), rng.integers(0, 3))
            mask[:, rng.integers(0, 384) :] = rng.integers(0, 3)
        else:
            mask = np.full((216, 384), rng.integers(0, 3))
        s = np.linspace(0.05, 1, 80) * rng.uniform(-3, 8, (6, 1))
        bend = rng.normal(0, 0.3, (6, 1))
        jobs.append((mask.astype(np.uint8), np.stack([s, bend * s**2 / 2 + rng.normal(0, 0.4, (6, 1))], -1)))
    return jobs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips, sam = load(), sam_labeled(load())[PICK.read_text()]
    prob = np.load(MODEL / "robot_prob.npz")
    sources = {
        "model": {c: [to_mask(p >= THRESHOLD) for p in prob[c]] for c in clips},
        "sam2": sam,
        "labels": {c: d["labels"] for c, d in clips.items()},
    }
    sets = {}
    for name, masks in sources.items():
        sets[name] = [(masks[c][j], row[j][..., :2].astype(np.float64)) for c, d in clips.items() for run in d["plans"].values() for row in run for j in range(15)]
    sets["random"] = random_jobs()
    with ProcessPoolExecutor(6) as pool:
        for name, jobs in sets.items():
            answers = list(pool.map(python_answer, jobs, chunksize=20))
            with open(OUT / f"{name}.bin", "wb") as f:
                f.write(np.array([len(jobs), 6, 80, 216, 384], np.int32).tobytes())
                for mask, plans in jobs:
                    f.write(mask.astype(np.uint8).tobytes() + plans.tobytes())
            np.savez(OUT / f"{name}.npz", index=np.array([a[0] for a in answers]), margins=np.stack([a[1] for a in answers]))
            idx = np.array([a[0] for a in answers])
            print(f"{name:7s}{len(jobs):5d} frames: kept {np.mean(idx == 0):.0%}, switched {np.mean(idx > 0):.0%}, stop {np.mean(idx < 0):.0%}")


if __name__ == "__main__":
    main()
