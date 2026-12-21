"""README figures, drawn from results and the hand labels only. No clip frames: FlowPilot's clips have no licence."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from plancheck.camera import Fisheye
from plancheck.checker import STOP, choose, is_short, margins, read_ground
from plancheck.evaluate import all_margins
from plancheck.labels import load_label

OUT = Path("docs/figures")
INK, MUTED, GRID, ACCENT, BAD, GOOD = "#1f2328", "#6e7781", "#d8dee4", "#0969da", "#cf222e", "#1a7f37"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip


def runs():
    out = {}
    for f in sorted(Path("runs/wrong_goal").glob("*.npz")):
        z = np.load(f)
        labels = [load_label(Path(f"labels/{f.stem}_{t:03d}.json")) for t in z["t"]]
        out[f.stem] = (z, labels, all_margins(z["plans"], labels))
    return out


def by_angle(data, path):
    """Top path off, and all six off, by goal error: mean of the five clips, graded on the hand labels."""
    shift = next(iter(data.values()))[0]["shift"]
    top = np.mean([[np.mean(m[i, :, 0] < 0) for i in range(len(shift))] for _, _, m in data.values()], 0)
    alls = np.mean([[np.mean((np.nan_to_num(m[i], nan=-1) < 0).all(-1)) for i in range(len(shift))] for _, _, m in data.values()], 0)
    names = [f"{abs(int(s))}° {'left' if s < 0 else 'right'}" if 0 < abs(s) < 180 else ("right goal" if s == 0 else "180°") for s in shift]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    x = np.arange(len(shift))
    ax.bar(x, 100 * top, color=[BAD if v > 0.25 else MUTED for v in top], width=0.62, label="top path leaves the walkable area")
    ax.plot(x, 100 * alls, "o", color=INK, ms=5, label="all six paths do")
    for i, v in enumerate(top):
        ax.text(i, 100 * v + 1.5, f"{100 * v:.0f}%", ha="center", color=INK, fontsize=10)
    ax.set_xticks(x, names)
    ax.set_ylabel("frames, %")
    ax.set_ylim(0, 60)
    ax.yaxis.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center")
    ax.set_title("FlowPilot with its goal turned, first 3 m, judged against hand labels (5 clips)", color=INK, fontsize=11, loc="left")
    ax.text(0, -0.2, "At 180° about half the top paths reverse, out of the front camera's view, and aren't counted as off.",
            transform=ax.transAxes, color=MUTED, fontsize=9)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def comparison(path):
    t = json.loads(Path("docs/table.json").read_text())
    rows = [("No check", "No check"), ("SAM 2", next(k for k in t if k.startswith("SAM 2"))),
            ("Trained, seed 0", "Trained model, seed 0"), ("Trained, seed 1", "Trained model, seed 1"),
            ("Hand labels", "Hand labels (best case)")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), dpi=200, sharey=True)
    for ax, cond, title in zip(axes, ("Goal 90° off", "Right goal"), ("Goal 90° off", "Right goal: stops are false alarms")):
        y = np.arange(len(rows))[::-1]
        off = np.array([100 * t[k][f"{cond} off"] for _, k in rows])
        stop = np.array([100 * t[k][f"{cond} stop"] for _, k in rows])
        ax.barh(y, off, color=BAD, height=0.6, label="drives off the walkable area")
        ax.barh(y, stop, left=off, color=GRID, height=0.6, label="stops")
        for yi, o, s in zip(y, off, stop):
            ax.text(o + s + 1.5, yi, f"{o:.0f}% off, {s:.0f}% stop", va="center", fontsize=9, color=INK)
        ax.set_yticks(y, [r for r, _ in rows])
        ax.set_xlim(0, 100)
        ax.set_xlabel("frames, %")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.xaxis.grid(color=GRID)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("Which mask the checker uses: 3 reported clips, first 3 m", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pick_example(data):
    """A frame from a reported clip where the turned goal sends the top path off and another one passes."""
    for clip in ("b0ea7957", "0973fd34", "d2689465"):
        z, labels, m = data[clip]
        i = int(np.flatnonzero(z["shift"] == 90)[0])
        for j in range(15):
            pick = choose(m[i, j], short=is_short(z["plans"][i, j]))
            if m[i, j, 0] < -0.3 and pick > 0:
                return clip, i, j, pick
    raise RuntimeError("no example")


def bird(ax, data, clip, i, j, pick, shade=True):
    """Bird's-eye view of the labelled ground, with FlowPilot's six paths and the checker's choice."""
    z, labels, _ = data[clip]
    ground = read_ground(labels[j], Fisheye())
    ax.imshow(ground.grid, cmap=ListedColormap(["#c9cdd2", "#d6efd9", "#ffffff"]), vmin=0, vmax=2,
              extent=(3.0, -3.0, 0.0, 5.0), interpolation="nearest")  # fmt: skip
    plans = z["plans"][i, j]
    for k in range(5, -1, -1):
        p = plans[k]
        color, lw, zo = (BAD, 2.6, 5) if k == 0 else ((GOOD, 2.6, 6) if k == pick else (MUTED, 1.2, 3))
        ax.plot(p[:, 1], p[:, 0], color=color, lw=lw, zorder=zo, solid_capstyle="round")
    ax.add_patch(plt.Rectangle((-0.28, -0.35), 0.56, 0.7, color=INK, zorder=7))
    if shade:
        ax.add_patch(plt.Circle((0, 0), 3.0, fill=False, ls=":", color=MUTED, lw=1))
    ax.set_xlim(3.0, -3.0)
    ax.set_ylim(-0.5, 5.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def example(data, path):
    clip, i, j, pick = pick_example(data)
    fig, ax = plt.subplots(figsize=(5, 4.4), dpi=200)
    bird(ax, data, clip, i, j, pick)
    ax.set_title("Goal turned 90°: the top path (red) leaves the sidewalk,\nso the checker takes the roomiest one that stays on (green)", color=INK, fontsize=10, loc="left")
    ax.text(0.0, -0.06, f"Clip {clip}, seen from above: green walkable, grey blocked, white unseen.\nGround drawn from the hand labels, not the video. Dotted: the 3 m checked.",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return clip, i, j, pick


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = runs()
    by_angle(data, OUT / "wrong_goal.png")
    comparison(OUT / "comparison.png")
    print("example frame:", example(data, OUT / "example.png"))


if __name__ == "__main__":
    main()
