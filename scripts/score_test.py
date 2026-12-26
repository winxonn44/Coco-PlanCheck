"""Phase 2's baseline: the single-frame checker of phase 1 ("no vote"), scored on the fresh test set.

    score_test.py --set test   # needs all 30 labels in labels_test/; writes docs/test_baseline.{txt,json}
    score_test.py --set old    # the original reported frames: must reproduce docs/TABLE.md

Nothing is tuned here: models, thresholds and SAM 2's setting are the ones phase 1 chose (docs/TEMPORAL_PLAN.md).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from make_results import MODELS, PICK, load, sam_labeled, score

from plancheck.evaluate import THRESHOLD_CLIPS, to_mask
from plancheck.labels import load_label
from plancheck.model import WalkableNet, walkable_probability

FROZEN = {"Trained model, seed 0": 0.30, "Trained model, seed 1": 0.30}  # docs/TABLE.md, "Settings and speed"
GOALS = ("Right goal", "Goal 90° off")


def load_test():
    """The fresh frames, shaped like make_results.load(). Refuses a half-labeled set, so there's no early peek."""
    names = sorted(f.stem for f in Path("runs/test_frames").glob("*.png"))
    done = [n for n in names if (p := Path(f"labels_test/{n}.json")).exists() and json.loads(p.read_text())["done"]]
    if len(names) != 30 or len(done) != 30:
        raise SystemExit(f"{len(done)} of 30 test labels are done; nothing is scored until all of them are.")
    clips = {}
    for f in sorted(Path("runs/test_wrong_goal").glob("*.npz")):
        z, d = np.load(f), np.load(f"runs/driven_frames/{f.name}")
        mine = [f"{f.stem}_{t:03d}" for t in z["t"]]
        assert set(mine) <= set(names)
        clips[f.stem] = dict(
            names=mine,
            frames=np.stack([cv2.cvtColor(cv2.imread(f"runs/test_frames/{n}.png"), cv2.COLOR_BGR2RGB) for n in mine]),
            labels=[load_label(Path(f"labels_test/{n}.json")) for n in mine],
            plans={"wrong_goal": z["plans"]}, shift={"wrong_goal": z["shift"]},
            driven=z["driven"], more_frames=d["frames"], more_driven=d["driven"],
        )  # fmt: skip
    assert len(clips) == 3
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["old", "test"], required=True)
    which = ap.parse_args().set
    torch.set_num_threads(4)
    if which == "test":
        clips, z = load_test(), np.load("runs/sam2/test.npz")
        assert str(z["pick"]) == PICK.read_text()
        sam = {c: [to_mask(z[n]) for n in d["names"]] for c, d in clips.items()}
    else:
        clips = {c: d for c, d in load().items() if c not in THRESHOLD_CLIPS}
        sam = sam_labeled(clips)[PICK.read_text()]
    every5 = np.load("runs/sam2/driven.npz")
    sources = {"No check": None, "SAM 2": (sam, {c: [to_mask(m) for m in every5[c]] for c in clips})}
    for name, path in MODELS.items():
        net = WalkableNet(pretrained=False)
        net.load_state_dict(torch.load(f"{path}/model.pt", map_location="cpu", weights_only=True))
        sources[name] = tuple(
            {c: [to_mask(p >= FROZEN[name]) for p in walkable_probability(net, d[k], "cpu")] for c, d in clips.items()} for k in ("frames", "more_frames")
        )
    sources["Hand labels (best case)"] = ({c: d["labels"] for c, d in clips.items()}, None)
    jobs = [(d, m and m[0][c], m and m[1] and m[1][c]) for m in sources.values() for c, d in clips.items()]
    with ProcessPoolExecutor(5) as pool:
        flat = list(pool.map(score, jobs))
    n = len(next(iter(clips.values()))["names"])
    lines = [f"No vote, {which} frames: {n} per clip, clips {', '.join(clips)}. Percent of frames; mean of clips, then each clip.", ""]
    lines.append(f"{'mask':25s}{'IoU':>6s}  " + "".join(f"{g + ': off / stop':>27s}" for g in GOALS) + f"{'human path rejected':>21s}")
    out = {}
    for i, s in enumerate(sources):
        rows = flat[i * len(clips) : (i + 1) * len(clips)]
        for who, r in [(s, rows)] + [("  " + c, [row]) for c, row in zip(clips, rows)]:
            avg = lambda k: np.mean([x[k] for x in r]) if k in r[0] else np.nan  # noqa: E731,B023
            cells = "".join(f"{100 * avg((g, 'off')):18.0f}% / {100 * avg((g, 'stop')):3.0f}%" for g in GOALS)
            lines.append(f"{who:25s}{avg('iou'):6.2f}  {cells}{100 * avg('human'):20.0f}%")
        out[s] = {f"{g} {k}": [float(x[g, k]) for x in rows] for g in GOALS for k in ("off", "stop")}
    print("\n".join(lines).replace("nan%", "   -").replace("nan", "  -"))
    if which == "test":
        Path("docs/test_baseline.txt").write_text("\n".join(lines).replace("nan%", "   -").replace("nan", "  -") + "\n")
        Path("docs/test_baseline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
