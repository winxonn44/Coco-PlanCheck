"""Score a trained model on the hand-labeled robot frames, following docs/EVAL_PLAN.md."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from plancheck.checker import STOP, choose, is_short
from plancheck.evaluate import THRESHOLD_CLIPS, THRESHOLDS, all_margins, balanced, iou, rejects, to_mask
from plancheck.labels import load_label
from plancheck.model import WalkableNet, walkable_probability

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", type=Path, default=[Path("runs/bruinml/train/main"), Path("runs/bruinml/train/flat")])
    ap.add_argument("--tune-only", action="store_true", help="show only the two threshold clips, to pick a recipe")
    a = ap.parse_args()
    clips = {}
    for f in sorted(Path("runs/wrong_goal").glob("*.npz")):
        z = np.load(f)
        names = [f"{f.stem}_{t:03d}" for t in z["t"]]
        frames = np.stack([cv2.cvtColor(cv2.imread(f"runs/label_frames/{n}.png"), cv2.COLOR_BGR2RGB) for n in names])
        labels = [load_label(Path(f"labels/{n}.json")) for n in names]
        clips[f.stem] = dict(shift=z["shift"], plans=z["plans"], driven=z["driven"][None, :, None], frames=frames, labels=labels,
                             truth=all_margins(z["plans"], labels), short=is_short(z["plans"]))
    tune = [c for c in clips if c[:8] in THRESHOLD_CLIPS]
    assert len(tune) == 2 and len(clips) == 5, list(clips)
    recipes = {}
    if a.tune_only:
        clips = {c: clips[c] for c in tune}
    for path in a.models:
        net = WalkableNet(pretrained=False)
        net.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        prob = {c: walkable_probability(net, d["frames"], "cpu") for c, d in clips.items()}
        score = []
        for t in THRESHOLDS:
            m = {c: all_margins(clips[c]["plans"], [to_mask(p >= t) for p in prob[c]]) for c in tune}
            score.append(np.mean([balanced(clips[c]["truth"], m[c]) for c in tune]))
        t = THRESHOLDS[len(score) - 1 - int(np.argmax(score[::-1]))]
        recipes.setdefault(path.name.rsplit("_s", 1)[0], []).append(max(score))
        print(f"\n== {path.name}: threshold {t:.2f} (balanced accuracy on the two threshold clips {max(score):.3f})")
        print("   " + "  ".join(f"{x:.2f}:{s:.3f}" for x, s in zip(THRESHOLDS, score)))
        print(f"{'clip':10s} {'IoU':>5s} {'bal.acc':>7s} | right goal: {'off':>4s} {'w/check':>7s} {'stops':>5s} {'false rej':>9s} | goal 90 L/R: "
              f"{'off':>4s} {'w/check':>7s} {'stops':>5s} {'caught':>7s} | human path rejected")
        for c, d in clips.items():
            masks = [to_mask(p >= t) for p in prob[c]]
            inter, union = np.sum([iou(k, l) for k, l in zip(masks, d["labels"])], axis=0)
            m, tr, sh = all_margins(d["plans"], masks), d["truth"], d["short"]
            zero, turn = np.flatnonzero(d["shift"] == 0), np.flatnonzero(np.abs(d["shift"]) == 90)
            assert len(zero) == 1 and len(turn) == 2, d["shift"]

            def drive(rows):
                pick = np.array([[choose(m[i, j], short=sh[i, j]) for j in range(m.shape[1])] for i in rows])
                got = np.array([[tr[i, j, p] if p != STOP else np.inf for j, p in enumerate(q)] for i, q in zip(rows, pick)])
                return np.mean(tr[rows, :, 0] < 0), np.mean(got < 0), np.mean(pick == STOP)

            live = ~sh[..., 0]  # a top path that plans to stop is kept, not checked
            good, bad = live[zero] & (tr[zero, :, 0] >= 0), live[turn] & (tr[turn, :, 0] < 0)
            rej = rejects(m[..., 0])
            human = rejects(all_margins(d["driven"], masks))
            r, w = drive(zero), drive(turn)
            print(f"{c[:8]:8s}{'* ' if c in tune else '  '} {inter / union:5.3f} {balanced(tr, m):7.3f} |             {r[0]:4.0%} {r[1]:7.0%} {r[2]:5.0%} "
                  f"{rej[zero][good].sum():5d}/{good.sum():<3d} |              {w[0]:4.0%} {w[1]:7.0%} {w[2]:5.0%} {rej[turn][bad].sum():3d}/{bad.sum():<3d} | {human.sum()}/{human.size}")
        if a.tune_only:
            continue
        np.savez_compressed(path / "robot_prob.npz", **{c: p.astype(np.float16) for c, p in prob.items()})
    print("\n* threshold clips: not part of the reported result")
    for r, s in recipes.items():
        print(f"recipe {r}: mean balanced accuracy {np.mean(s):.3f} over {len(s)} seed(s)")


if __name__ == "__main__":
    main()
