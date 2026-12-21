"""Save every 5th frame of each clip with the path a human drove next, for the false-alarm check."""

import argparse
from pathlib import Path

import numpy as np

from plancheck.run_policy import H, driven_path, load_clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowpilot", type=Path, default=Path("../FlowPilot-main"))
    ap.add_argument("--out", type=Path, default=Path("runs/driven_frames"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for clip in sorted(p for p in (a.flowpilot / "mini_data").iterdir() if p.is_dir()):
        c = load_clip(clip)
        t = np.arange(0, len(c["frames"]) - H, 5)
        np.savez_compressed(a.out / f"{clip.name[:8]}.npz", t=t, frames=c["frames"][t], driven=np.stack([driven_path(c, i) for i in t]))
        print(clip.name[:8], len(t), "frames")


if __name__ == "__main__":
    main()
