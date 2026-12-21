"""Grade FlowPilot's paths against the hand labels, and see what a perfect-eyesight checker could do.

The checker here reads the hand labels themselves, so it shows the best any trained mask could reach.
"off": part of a 0.56 m wide robot leaves the labeled walkable ground. "far off": by more than 0.3 m,
which is past any sloppiness in the labels. A top path that plans to stop is kept. One the front camera can't see is never called safe.
Neither counts as "off".
"""

import argparse
from pathlib import Path

import numpy as np

from plancheck.camera import Fisheye
from plancheck.checker import STOP, choose, is_short, margins, read_ground
from plancheck.labels import load_label

FAR = -0.3


def grade(run: Path, max_m: float):
    """Margins per clip: {clip: (error sizes, margins [error, frame, path], driven margins, gap to driven, short)}."""
    out = {}
    for f in sorted(run.glob("*.npz")):
        z = np.load(f)
        ground = [read_ground(load_label(Path(f"labels/{f.stem}_{t:03d}.json")), Fisheye()) for t in z["t"]]
        m = np.array([[margins(p, g, max_m) for p, g in zip(row, ground)] for row in z["plans"]])
        d = np.array([margins(p[None], g, max_m)[0] for p, g in zip(z["driven"], ground)])
        gap = np.linalg.norm(z["plans"][..., :2] - z["driven"][None, :, None], axis=-1).mean(-1)
        out[f.stem] = (z["shift"], m, d, gap, is_short(z["plans"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, default=[Path("runs/wrong_goal"), Path("runs/policy")])
    ap.add_argument("--max-m", type=float, default=3.0)
    a = ap.parse_args()
    print(f"First {a.max_m:g} m checked. Percent of frames, averaged over clips so each clip counts once.")
    for run in a.runs:
        g = grade(run, a.max_m)
        sizes = next(iter(g.values()))[0]
        mean = lambda fn: np.mean([[100 * np.mean(fn(m[i], sh[i])) for i in range(len(sizes))] for _, m, _, _, sh in g.values()], axis=0)  # noqa: E731,B023
        show = lambda name, v, p="5.0f": print(f"  {name:44s}" + " ".join(f"{x:{p}}" for x in v))  # noqa: E731
        print(f"\n== {run.name}: size of the error")
        show("", sizes)
        show("top path off", mean(lambda m, s: m[:, 0] < 0))
        show("top path far off", mean(lambda m, s: m[:, 0] < FAR))
        show("top path plans to stop (kept, unchecked)", mean(lambda m, s: s[:, 0]))
        picks = {r: lambda m, s, r=r: np.array([choose(x, r, short=y) for x, y in zip(m, s)]) for r in ("next", "widest")}
        show("top path out of view, e.g. reversing", mean(lambda m, s: np.isnan(m[:, 0]) & ~s[:, 0]))
        show("checker stops", mean(lambda m, s: picks["widest"](m, s) == STOP))
        show("checker switches to another path", mean(lambda m, s: picks["widest"](m, s) > 0))
        n_off = [sum(int((m[i, :, 0] < 0).sum()) for _, m, _, _, _ in g.values()) for i in range(len(sizes))]
        saved = [sum(int(((m[i, :, 0] < 0) & (picks["next"](m[i], sh[i]) != STOP)).sum()) for _, m, _, _, sh in g.values()) for i in range(len(sizes))]
        show("frames with the top path off (of 75)", n_off, "5d")
        show("  ... where another path passes", saved, "5d")
        for r in picks:
            gaps = []
            for i in range(len(sizes)):
                v = [gap[i, j, c] for _, m, _, gap, sh in g.values() for j, c in enumerate(picks[r](m[i], sh[i])) if c > 0]
                gaps.append(np.mean(v) if v else np.nan)
            show(f"  gap to human path after a switch, {r} (m)", gaps, "5.2f")
        tops = [np.mean([gap[i, j, 0] for _, m, _, gap, sh in g.values() for j, c in enumerate(picks["next"](m[i], sh[i])) if c > 0] or [np.nan]) for i in range(len(sizes))]
        show("  gap to human path of the rejected top (m)", tops, "5.2f")
        print("  per clip, top path off / far off, %")
        for clip, (_, m, _, _, _) in g.items():
            show(clip, [100 * np.mean(x[:, 0] < 0) for x in m])
            show("", [100 * np.mean(x[:, 0] < FAR) for x in m])
    d = np.concatenate([d for _, _, d, _, _ in g.values()])
    print(f"\nHuman-driven path: off in {np.sum(d < 0)}, far off in {np.sum(d < FAR)} of {len(d)} frames (false alarms)")


if __name__ == "__main__":
    main()
