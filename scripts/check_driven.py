"""Do the labels agree with where a human drove? Nothing about FlowPilot is used here."""

from pathlib import Path

import numpy as np

from plancheck.camera import Fisheye
from plancheck.checker import margins, read_ground
from plancheck.labels import load_label

allm = []
for f in sorted(Path("runs/policy").glob("*.npz")):
    z = np.load(f)
    m = np.array([margins(d[None], read_ground(load_label(Path(f"labels/{f.stem}_{t:03d}.json")), Fisheye()))[0]
                  for t, d in zip(z["t"], z["driven"])])
    allm.append(m)
    bad = [f"{t}:{v:+.2f}" for t, v in zip(z["t"], m) if not v >= 0]
    print(f"{f.stem}  driven path passes {np.sum(m >= 0):2d}/15  median room {np.nanmedian(m):+.2f} m  fails {bad}")
m = np.concatenate(allm)
print(f"all: {np.sum(m >= 0)}/{len(m)} pass; {np.sum(m < -0.3)} fail by more than 0.3 m; {np.isnan(m).sum()} unchecked")
