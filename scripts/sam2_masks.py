"""SAM 2 walkable masks, using VoroNav's Sam2Floor. Run with VoroNav's own Python, which has SAM 2 installed:

    <voronav>/.venv/bin/python -B scripts/sam2_masks.py --voronav <voronav>              # labeled frames, all 8 settings
    <voronav>/.venv/bin/python -B scripts/sam2_masks.py --voronav <voronav> --pick tiny/top_score/default   # every 5th frame

Only reads from the VoroNav folder.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image
from voronav.vision.segment import Prompts, Sam2Floor, default_floor_prompts, select_mask

H, W = 216, 384
DEFAULT = default_floor_prompts(H, W)
PROMPTS = {"default": DEFAULT, "sky": Prompts(DEFAULT.positive, ((0.3 * W, 0.1 * H), (0.7 * W, 0.1 * H)))}
RULES = ("top_score", "largest_consistent")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voronav", type=Path, required=True)
    ap.add_argument("--pick", help="model/rule/prompt")
    ap.add_argument("--test-set", action="store_true", help="with --pick: the fresh test frames, not every 5th frame")
    ap.add_argument("--out", type=Path, default=Path("runs/sam2"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    weights = a.voronav / "data/raw/sam2"
    if a.pick:
        model, rule, prompt = a.pick.split("/")
        seg = Sam2Floor(model, select=rule, checkpoint_dir=weights)
        out, ms = {}, []
        if a.test_set:
            frames = sorted(Path("runs/test_frames").glob("*.png"))
            assert len(frames) == 30
            masks = {f.stem: seg.segment_image(np.array(Image.open(f).convert("RGB")), PROMPTS[prompt]) for f in frames}
            np.savez_compressed(a.out / "test.npz", pick=a.pick, **masks)
            print(len(masks), "masks for the test set")
            return
        for f in sorted(Path("runs/driven_frames").glob("*.npz")):
            masks = []
            for frame in np.load(f)["frames"]:
                t0 = time.perf_counter()
                masks.append(seg.segment_image(frame, PROMPTS[prompt]))
                ms.append(1e3 * (time.perf_counter() - t0))
            out[f.stem] = np.stack(masks)
            print(f.stem, len(masks), f"median {np.median(ms):.0f} ms on {seg.device}", flush=True)
        np.savez_compressed(a.out / "driven.npz", pick=a.pick, ms=np.median(ms[5:]), device=seg.device, **out)
        return
    frames = sorted(Path("runs/label_frames").glob("*.png"))
    assert len(frames) == 75
    for model in ("tiny", "small"):
        seg = Sam2Floor(model, checkpoint_dir=weights)
        masks = {}
        for f in frames:
            rgb = np.array(Image.open(f).convert("RGB"))
            for name, prompts in PROMPTS.items():
                seg.last_choices = []
                cand, _ = seg._candidates(rgb, prompts)
                for rule in RULES:
                    k = select_mask(cand, seg.last_choices[-1]["scores"], prompts, rule)
                    masks[f"{model}/{rule}/{name}/{f.stem}"] = cand[k]
        np.savez_compressed(a.out / f"labeled_{model}.npz", **{k.replace("/", "|"): v for k, v in masks.items()})
        print(model, len(masks), "masks", flush=True)


if __name__ == "__main__":
    main()
