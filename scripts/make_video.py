"""The 60-second video, docs/plancheck.mp4: diagrams and results only, no clip frames (FlowPilot's clips have no licence)."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from make_figures import ACCENT, BAD, GOOD, GRID, INK, MUTED, pick_example, runs
from matplotlib.colors import ListedColormap

from plancheck.camera import Fisheye
from plancheck.checker import read_ground

FPS, W, H = 30, 1280, 720
OUT = Path("docs/plancheck.mp4")
SCENES = [("title", 5), ("six", 8), ("turn", 9), ("bars", 10), ("check", 9), ("results", 11), ("ros", 5), ("limits", 6)]
DATA = None


def ease(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


def canvas():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    return fig


def text(fig, x, y, s, size=26, color=INK, alpha=1.0, weight="normal", **kw):
    fig.text(x, y, s, fontsize=size, color=color, alpha=alpha, weight=weight, family="Helvetica", **kw)


def heading(fig, s, t, sub=None):
    text(fig, 0.05, 0.88, s, 30, alpha=ease(t * 4), weight="bold")
    if sub:
        text(fig, 0.05, 0.81, sub, 19, MUTED, alpha=ease(t * 4 - 0.5))


def ground_axes(fig, frame, rect=(0.52, 0.05, 0.44, 0.78)):
    clip, i, j, pick = frame
    labels = DATA[clip][1]
    ax = fig.add_axes(rect)
    ax.imshow(read_ground(labels[j], Fisheye()).grid, cmap=ListedColormap(["#c9cdd2", "#d6efd9", "#ffffff"]), vmin=0, vmax=2,
              extent=(3.0, -3.0, 0.0, 5.0), interpolation="nearest")  # fmt: skip
    ax.add_patch(plt.Rectangle((-0.28, -0.35), 0.56, 0.7, color=INK, zorder=9))
    ax.set_xlim(3.0, -3.0)
    ax.set_ylim(-0.5, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def draw_paths(ax, plans, grow=1.0, alpha=1.0, colors=None, widths=None):
    n = max(2, int(80 * grow))
    for k in range(5, -1, -1):
        p = plans[k][:n]
        c = colors[k] if colors else (ACCENT if k == 0 else MUTED)
        lw = widths[k] if widths else (3 if k == 0 else 1.4)
        ax.plot(p[:, 1], p[:, 0], color=c, lw=lw, alpha=alpha, solid_capstyle="round", zorder=5 if k == 0 else 4)


def scene_frame(job):
    name, t, frame = job
    fig = canvas()
    clip, i, j, pick = frame
    z = DATA[clip][0]
    right = z["plans"][int(np.flatnonzero(z["shift"] == 0)[0]), j]
    turned = z["plans"][i, j]
    if name == "title":
        text(fig, 0.08, 0.56, "PlanCheck", 64, alpha=ease(t * 3), weight="bold")
        text(fig, 0.08, 0.45, "Which wrong goals send FlowPilot off the sidewalk,", 28, alpha=ease(t * 3 - 0.4))
        text(fig, 0.08, 0.39, "and can a small camera check catch them?", 28, alpha=ease(t * 3 - 0.6))
        text(fig, 0.08, 0.22, "Diagrams and results only: FlowPilot's clips can't be shown.", 16, MUTED, alpha=ease(t * 3 - 1))
    elif name == "six":
        heading(fig, "FlowPilot proposes six ranked paths", t, "The robot drives the first. Nothing checks them against the camera.")
        ax = ground_axes(fig, frame)
        draw_paths(ax, right, grow=ease(t * 1.6 - 0.2))
        text(fig, 0.05, 0.55, "Seen from above, ground from my hand labels:", 17, MUTED, alpha=ease(t * 3 - 1))
        for k, (c, s) in enumerate([("#d6efd9", "walkable"), ("#c9cdd2", "blocked"), ("#eeeeee", "unseen")]):
            fig.patches.append(plt.Rectangle((0.06, 0.47 - 0.06 * k), 0.025, 0.04, color=c, transform=fig.transFigure, alpha=ease(t * 3 - 1.2)))
            text(fig, 0.1, 0.475 - 0.06 * k, s, 18, alpha=ease(t * 3 - 1.2))
        text(fig, 0.05, 0.22, "Blue: the top path, which the robot drives.", 18, ACCENT, alpha=ease(t * 3 - 1.5))
    elif name == "turn":
        heading(fig, "Now turn the goal 90°", t, "As if the route tracker had locked on to the wrong street.")
        ax = ground_axes(fig, frame)
        a = ease(t * 2 - 0.3)
        draw_paths(ax, right, alpha=1 - a)
        draw_paths(ax, turned, alpha=a, colors=[BAD if a > 0.6 else ACCENT] + [MUTED] * 5)
        text(fig, 0.05, 0.5, "The top path now heads off the sidewalk.", 22, BAD, alpha=ease(t * 2 - 1.1))
        text(fig, 0.05, 0.42, "Another of the six still stays on it.", 22, alpha=ease(t * 2 - 1.4))
    elif name == "bars":
        heading(fig, "60° is fine. 90° is not.", t, "Top path leaves the walkable area, % of frames, 5 clips, first 3 m")
        top = DATA["_top"]
        names = ["90° L", "60° L", "30° L", "right\ngoal", "30° R", "60° R", "90° R", "180°"]
        ax = fig.add_axes((0.08, 0.12, 0.86, 0.58))
        g = ease(t * 1.8 - 0.1)
        x = np.arange(len(top))
        ax.bar(x, 100 * top * g, color=[BAD if v > 0.25 else MUTED for v in top], width=0.6)
        for k, v in enumerate(top):
            ax.text(k, 100 * v * g + 1.5, f"{100 * v * g:.0f}%", ha="center", fontsize=18, color=INK, alpha=g)
        ax.set_xticks(x, names, fontsize=16, color=MUTED)
        ax.set_ylim(0, 50)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        text(fig, 0.6, 0.62, "GPS 10 m off: 8-9%, no worse than none", 17, MUTED, alpha=ease(t * 2 - 1.2))
    elif name == "check":
        heading(fig, "The check", t, "Keep the top path if a 0.56 m wide robot stays on walkable ground for 3 m.")
        ax = ground_axes(fig, frame)
        a = ease(t * 2.2 - 0.2)
        colors = [BAD] + [MUTED] * 5
        widths = [3, 1.4, 1.4, 1.4, 1.4, 1.4]
        if a > 0.5:
            colors[pick], widths[pick] = GOOD, 3.5
        draw_paths(ax, turned, colors=colors, widths=widths)
        ax.add_patch(plt.Circle((0, 0), 3.0, fill=False, ls=":", color=MUTED, lw=1.2))
        lines = [("Top path fails: rejected.", BAD), ("Take the passing path with the most room.", GOOD), ("If none passes: stop.", INK)]
        for k, (s, c) in enumerate(lines):
            text(fig, 0.05, 0.58 - 0.08 * k, s, 22, c, alpha=ease(t * 2.6 - 0.5 - 0.35 * k))
        text(fig, 0.05, 0.22, "Distances to the edge: VoroNav's jump-flooding engine.", 17, MUTED, alpha=ease(t * 3 - 1.8))
    elif name == "results":
        heading(fig, "With the goal 90° off", t, "3 clips held out from all tuning: drives off / stops, % of frames")
        tab = DATA["_table"]
        rows = [("No check", "No check"), ("SAM 2", next(k for k in tab if k.startswith("SAM 2"))),
                ("Trained model, run 1", "Trained model, seed 0"), ("Trained model, run 2", "Trained model, seed 1")]  # fmt: skip
        ax = fig.add_axes((0.25, 0.14, 0.7, 0.58))
        g = ease(t * 1.6 - 0.1)
        y = np.arange(len(rows))[::-1]
        off = np.array([100 * tab[k]["Goal 90° off off"] for _, k in rows])
        stop = np.array([100 * tab[k]["Goal 90° off stop"] for _, k in rows])
        ax.barh(y, off * g, color=BAD, height=0.55)
        ax.barh(y, stop * g, left=off * g, color=GRID, height=0.55)
        for yi, o, s in zip(y, off, stop):
            ax.text((o + s) * g + 1.2, yi, f"{o:.0f}% off, {s:.0f}% stop", va="center", fontsize=18, color=INK, alpha=g)
        ax.set_yticks(y, [r for r, _ in rows], fontsize=18)
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        text(fig, 0.05, 0.05, "SAM 2's masks fit better, but it stops in 40% of frames even with the right goal, and is 34x slower.",
             16, MUTED, alpha=ease(t * 2 - 1.2))  # fmt: skip
    elif name == "ros":
        heading(fig, "Also a C++ ROS 2 node", t)
        for k, s in enumerate(["2.8 ms per check", "Same choices as Python on all 22,650 test paths", "Missing or malformed input: STOP"]):
            text(fig, 0.08, 0.62 - 0.12 * k, s, 30, alpha=ease(t * 3 - 0.5 - 0.4 * k))
    elif name == "limits":
        heading(fig, "What this doesn't show", t)
        items = ["Five clips, replayed: paths flagged, not crashes avoided.",
                 "A 90° wrong goal is rare: 0.7% of starts with 10 m of GPS error.",
                 "Code, every number and its limits: the PlanCheck README"]  # fmt: skip
        for k, s in enumerate(items):
            text(fig, 0.08, 0.64 - 0.12 * k, s, 24, INK if k < 2 else ACCENT, alpha=ease(t * 3 - 0.4 - 0.4 * k))
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return cv2.imencode(".png", img[..., ::-1])[1].tobytes()


def init():
    global DATA
    plt.rcParams["font.family"] = "Helvetica"
    DATA = runs()
    shift = DATA[next(iter(DATA))][0]["shift"]
    DATA["_top"] = np.mean([[np.mean(m[i, :, 0] < 0) for i in range(len(shift))] for _, _, m in (v for k, v in DATA.items() if not k.startswith("_"))], 0)
    DATA["_table"] = json.loads(Path("docs/table.json").read_text())


def main():
    init()
    frame = pick_example({k: v for k, v in DATA.items() if not k.startswith("_")})
    jobs = [(name, f / (sec * FPS), frame) for name, sec in SCENES for f in range(sec * FPS)]
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    with ProcessPoolExecutor(6, initializer=init) as pool:
        for png in pool.map(scene_frame, jobs, chunksize=15):
            writer.write(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR))
    writer.release()
    print(f"{OUT}: {len(jobs) / FPS:.0f} s, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
