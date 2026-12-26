"""Check the hand labels: all present and finished, sane, and easy to review by eye."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from plancheck.clearance import UNKNOWN, WALKABLE
from plancheck.labels import load_label

TINT = {WALKABLE: (60, 220, 60), UNKNOWN: (0, 210, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/labels"))
    ap.add_argument("--test", action="store_true", help="the fresh test set")
    a = ap.parse_args()
    frames, labels = ("runs/test_frames", "labels_test") if a.test else ("runs/label_frames", "labels")
    if a.test:
        a.out = Path("runs/labels_test")
    a.out.mkdir(parents=True, exist_ok=True)
    tiles, problems = {}, []
    for f in sorted(Path(frames).glob("*.png")):
        lab = Path(labels) / f"{f.stem}.json"
        img = cv2.imread(str(f))
        if not lab.exists() or not json.loads(lab.read_text())["done"]:
            problems.append(f"{f.stem}: {'not marked done' if lab.exists() else 'missing'}")
            mask = None
        else:
            mask = load_label(lab)
            polys = json.loads(lab.read_text())["polygons"]
            walk = mask == WALKABLE
            notes = []
            if walk[112:].mean() < 0.2:
                notes.append(f"walkable is only {100 * walk[112:].mean():.0f}% of the ground half")
            if walk[:104].any():
                notes.append("walkable above the horizon")
            if (mask[205, 150:234] == WALKABLE).mean() < 0.5:
                notes.append("ground right in front of the robot isn't walkable")
            if any(cv2.contourArea(np.float32(p["points"])) < 4 for p in polys):
                notes.append("a tiny shape, maybe a stray click")
            if notes:
                problems.append(f"{f.stem}: " + "; ".join(notes))
            for v, c in TINT.items():
                img[mask == v] = (0.6 * img[mask == v] + 0.4 * np.array(c)).astype(np.uint8)
        cv2.putText(img, f.stem[9:], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.setdefault(f.stem[:8], []).append(img)
    for clip, t in tiles.items():
        cv2.imwrite(str(a.out / f"{clip}.png"), np.vstack([np.hstack(t[k : k + 4] + [np.zeros_like(t[0])] * (4 - len(t[k : k + 4]))) for k in range(0, len(t), 4)]))
    n = sum(map(len, tiles.values()))
    print(f"{n} frames, {len(problems)} to look at")
    print("\n".join(problems))


if __name__ == "__main__":
    main()
