"""Build docs/TABLE.md from the saved runs. `scripts/reproduce.sh` makes any run that is missing."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from plancheck.camera import Fisheye
from plancheck.checker import choose, is_short, margins, read_ground
from plancheck.evaluate import RULES, THRESHOLD_CLIPS, THRESHOLDS, all_margins, balanced, drive, iou, rejects, to_mask
from plancheck.labels import load_label
from plancheck.model import WalkableNet, walkable_probability

MODELS = {"Trained model, seed 0": "runs/bruinml/round2/harsh_mix_s0", "Trained model, seed 1": "runs/bruinml/round2/harsh_mix_s1"}
CONDITIONS = [("Right goal", "wrong_goal", [0]), ("Goal 90° off", "wrong_goal", [-90, 90]), ("GPS 10 m off", "policy", [-10, 10])]
PICK = Path("runs/sam2/pick.txt")


def load():
    clips = {}
    for f in sorted(Path("runs/wrong_goal").glob("*.npz")):
        z, g, d = np.load(f), np.load(f"runs/policy/{f.name}"), np.load(f"runs/driven_frames/{f.name}")
        assert (z["t"] == g["t"]).all()
        names = [f"{f.stem}_{t:03d}" for t in z["t"]]
        clips[f.stem] = dict(
            names=names,
            frames=np.stack([cv2.cvtColor(cv2.imread(f"runs/label_frames/{n}.png"), cv2.COLOR_BGR2RGB) for n in names]),
            labels=[load_label(Path(f"labels/{n}.json")) for n in names],
            plans={"wrong_goal": z["plans"], "policy": g["plans"]},
            shift={"wrong_goal": z["shift"], "policy": g["shift"]},
            driven=z["driven"], more_frames=d["frames"], more_driven=d["driven"],
        )  # fmt: skip
    assert len(clips) == 5
    return clips


def tune_score(job):
    plans, truth, masks = job
    return balanced(truth, all_margins(plans, masks))


def tune(clips, options, pool):
    """Best option by mean balanced accuracy on the two threshold clips. options: {name: {clip: masks}}."""
    tune_clips = [c for c in clips if c in THRESHOLD_CLIPS]
    assert len(tune_clips) == 2
    truth = {c: all_margins(clips[c]["plans"]["wrong_goal"], clips[c]["labels"]) for c in tune_clips}
    jobs = [(clips[c]["plans"]["wrong_goal"], truth[c], m[c]) for m in options.values() for c in tune_clips]
    s = np.array(list(pool.map(tune_score, jobs))).reshape(-1, 2).mean(1)
    best = len(s) - 1 - int(np.argmax(s[::-1]))  # ties go to the later option: the higher threshold
    return list(options)[best], dict(zip(options, s))


def sam_labeled(clips):
    out = {}
    for model in ("tiny", "small"):
        z = np.load(f"runs/sam2/labeled_{model}.npz")
        for key in z.files:
            *setting, name = key.split("|")
            out.setdefault("/".join(setting), {})[name] = z[key]
    return {k: {c: [to_mask(v[n]) for n in d["names"]] for c, d in clips.items()} for k, v in out.items()}


def score(job):
    """All numbers for one mask source on one clip."""
    d, masks, more_masks = job
    got = {}
    if masks is not None:
        inter, union = np.sum([iou(m, y) for m, y in zip(masks, d["labels"])], axis=0)
        got["iou"] = inter / union
    for title, run, sizes in CONDITIONS:
        if run not in d["plans"]:  # the fresh test set has no GPS runs
            continue
        rows = [int(np.flatnonzero(d["shift"][run] == s)[0]) for s in sizes]
        plans = d["plans"][run][rows]
        truth, short = all_margins(plans, d["labels"]), is_short(plans)
        if masks is None:
            got[title, "off"], got[title, "stop"] = np.mean(truth[..., 0] < 0), 0.0
            continue
        for rule, (kind, fallback) in RULES.items():
            m = all_margins(plans, masks, kind)
            off, stop = drive(truth, m, short, fallback)
            got[title, rule, "off"], got[title, rule, "stop"] = off.mean(), stop.mean()
            if kind is margins and fallback == "widest":
                got[title, "off"], got[title, "stop"] = off.mean(), stop.mean()
                bad = truth[..., 0] < 0
                got[title, "caught"] = np.array([(rejects(m[..., 0]) & bad).sum(), bad.sum()])
                good = truth[..., 0] >= 0
                got[title, "wrongly rejected"] = np.array([(rejects(m[..., 0]) & good).sum(), good.sum()])
    if masks is not None:
        frames, paths = (more_masks, d["more_driven"]) if more_masks is not None else (masks, d["driven"])
        got["human"] = rejects(all_margins(paths[None, :, None], frames)).mean()
    return got


def speed(clips, net, t):
    """Median ms per frame: the model on CPU and the Mac's GPU, then the checker with six paths."""
    d = clips["d2689465"]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    ms = {}
    for dev in devices:
        net.to(dev)
        took = []
        for k in range(60):
            t0 = time.perf_counter()
            prob = walkable_probability(net, d["frames"][k % 15][None], dev)[0]
            took.append(1e3 * (time.perf_counter() - t0))
        ms[dev] = np.median(took[10:])
    net.to("cpu")
    took = []
    for k in range(40):
        plans, mask = d["plans"]["wrong_goal"][6, k % 15], to_mask(prob >= t)
        t0 = time.perf_counter()
        choose(margins(plans, read_ground(mask, Fisheye()), 3.0), short=is_short(plans))
        took.append(1e3 * (time.perf_counter() - t0))
    ms["checker"] = np.median(took[5:])
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick-sam", action="store_true", help="only choose SAM 2's setting, on the threshold clips")
    a = ap.parse_args()
    torch.set_num_threads(4)
    clips = load()
    with ProcessPoolExecutor(5) as pool:
        sam = sam_labeled(clips)
        pick, scores = tune(clips, sam, pool)
        if a.pick_sam:
            for k, v in scores.items():
                print(f"{k:38s}{v:.3f}")
            PICK.write_text(pick)
            print("picked", pick)
            return
        z = np.load("runs/sam2/driven.npz")
        if str(z["pick"]) != pick:
            raise SystemExit(f"runs/sam2/driven.npz is for {z['pick']}, not {pick}. Run scripts/reproduce.sh.")
        sources = {"No check": (None, None), f"SAM 2 ({pick})": (sam[pick], {c: [to_mask(m) for m in z[c]] for c in clips})}
        notes = [f"SAM 2 setting `{pick}`, threshold-clip balanced accuracy {scores[pick]:.3f}."]
        for name, path in MODELS.items():
            net = WalkableNet(pretrained=False)
            net.load_state_dict(torch.load(f"{path}/model.pt", map_location="cpu", weights_only=True))
            prob = {c: walkable_probability(net, d["frames"], "cpu") for c, d in clips.items()}
            options = {t: {c: [to_mask(p >= t) for p in prob[c]] for c in THRESHOLD_CLIPS} for t in THRESHOLDS}
            t, s = tune(clips, options, pool)
            notes.append(f"{name}: threshold {t:.2f}, threshold-clip balanced accuracy {s[t]:.3f}.")
            sources[name] = (
                {c: [to_mask(p >= t) for p in prob[c]] for c in clips},
                {c: [to_mask(p >= t) for p in walkable_probability(net, d["more_frames"], "cpu")] for c, d in clips.items()},
            )
        ms = speed(clips, net, t)
        sources["Hand labels (best case)"] = ({c: d["labels"] for c, d in clips.items()}, None)
        jobs = [(d, m and m[c], more and more[c]) for m, more in sources.values() for c, d in clips.items()]
        flat = list(pool.map(score, jobs))
    res = {s: dict(zip(clips, flat[i * 5 : i * 5 + 5])) for i, s in enumerate(sources)}
    reported = [c for c in clips if c not in THRESHOLD_CLIPS]
    mean = lambda s, k: np.mean([res[s][c][k] for c in reported])  # noqa: E731
    total = lambda s, k: "{}/{}".format(*sum(res[s][c][k] for c in reported))  # noqa: E731
    out = ["<!-- Made by scripts/reproduce.sh. Don't edit by hand. -->", "# Results", ""]
    out += ["Mean of the three reported clips, 15 labeled frames each, first 3 m, robot 0.56 m wide. Headline rule: clearance, widest.", ""]
    out += ["*Off*: the path driven leaves the labeled walkable ground. *Stop*: the checker found no passing path.", ""]
    out += ["| Mask | Walkable IoU | Right goal: off / stop | Goal 90° off: off / stop | GPS 10 m off: off / stop | Bad paths caught (90°) | Good paths rejected (right goal) | Human path rejected |", "|---|---|---|---|---|---|---|---|"]
    for s in sources:
        cell = [f"{mean(s, (t, 'off')):.0%} / {mean(s, (t, 'stop')):.0%}" for t, *_ in CONDITIONS]
        if sources[s][0] is None:
            out.append(f"| {s} | – | " + " | ".join(cell) + " | – | – | – |")
        else:
            out.append(f"| {s} | {mean(s, 'iou'):.2f} | " + " | ".join(cell) + f" | {total(s, ('Goal 90° off', 'caught'))} | {total(s, ('Right goal', 'wrongly rejected'))} | {mean(s, 'human'):.0%} |")
    out += ["", "Human path: every 5th frame, 64 per clip; for the hand labels, only the 15 labeled frames.", "", "## The three rules", "", "Goal 90° off, off / stop:", ""]
    out += ["| Mask | " + " | ".join(RULES) + " |", "|---" * (len(RULES) + 1) + "|"]
    g = "Goal 90° off"
    for s in list(sources)[1:]:
        out.append(f"| {s} | " + " | ".join(f"{mean(s, (g, r, 'off')):.0%} / {mean(s, (g, r, 'stop')):.0%}" for r in RULES) + " |")
    out += ["", "## Per clip", "", "Each cell: walkable IoU; goal 90° off, off / stop. Clips marked * set the thresholds and are not in the means above.", ""]
    out += ["| Mask | " + " | ".join(c + ("*" if c in THRESHOLD_CLIPS else "") for c in clips) + " |", "|---" * 6 + "|"]
    for s in sources:
        cells = [(f"{r['iou']:.2f}; " if "iou" in r else "") + f"{r[g, 'off']:.0%} / {r[g, 'stop']:.0%}" for r in res[s].values()]
        out.append(f"| {s} | " + " | ".join(cells) + " |")
    out += ["", "## Settings and speed", ""] + [f"- {n}" for n in notes]
    gpu = f", {ms['mps']:.0f} ms on its GPU" if "mps" in ms else ""
    out += [f"- Median per frame on a MacBook Air: trained model {ms['cpu']:.0f} ms on the CPU{gpu}; SAM 2 {float(z['ms']):.0f} ms on {z['device']}; checker {ms['checker']:.1f} ms for six paths."]
    out += ["- Five clips from one dataset, replayed. The robot never reacts, so these are paths flagged, not accidents avoided.", ""]
    Path("docs/TABLE.md").write_text("\n".join(out))
    summary = {s: {"iou": mean(s, "iou") if sources[s][0] is not None else None,
                   **{f"{t} {k}": mean(s, (t, k)) for t, *_ in CONDITIONS for k in ("off", "stop")}} for s in sources}
    summary["speed_ms"] = {"model_cpu": ms["cpu"], "sam2": float(z["ms"]), "checker_python": ms["checker"]}
    Path("docs/table.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    main()
