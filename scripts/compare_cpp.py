"""Compare the C++ checker's output files with Python's answers. Exits 1 on any different choice."""

import sys
from pathlib import Path

import numpy as np

OUT = Path("runs/ros")
bad = 0
for f in sorted(OUT.glob("*.out")):
    want = np.load(OUT / f"{f.stem}.npz")
    got = np.frombuffer(f.read_bytes(), np.dtype([("index", "<i4"), ("margins", "<f8", 6)]))
    assert len(got) == len(want["index"]), f"{f}: {len(got)} answers, expected {len(want['index'])}"
    a, b = got["margins"], want["margins"]
    same_kind = (np.isnan(a) == np.isnan(b)) & (np.isinf(a) == np.isinf(b))
    finite = np.isfinite(a) & np.isfinite(b)
    worst = np.abs(a[finite] - b[finite]).max() if finite.any() else 0.0
    wrong = int((got["index"] != want["index"]).sum())
    bad += wrong + int((~same_kind).sum()) + int(worst > 1e-9)
    print(f"{f.stem:7s}{len(got):5d} frames, {a.size} paths: {wrong} different choices, {(~same_kind).sum()} margins of another kind, largest difference {worst:.1e} m")
sys.exit(bad > 0)
