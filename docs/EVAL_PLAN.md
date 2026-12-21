# How the trained model is scored (written Dec 19, 2026, before any score on the robot frames)

- **Threshold clips:** `3e025efc` and `c7d48ccc`. **Reported clips:** `0973fd34`, `b0ea7957`, `d2689465`.
- **Threshold:** walkable if probability >= t, for t in 0.30, 0.35, ... 0.95. Pick the t with the best balanced
  accuracy on the two threshold clips, over all six paths at every goal error in `runs/wrong_goal`: does the
  model's mask agree with the labels that a path is off or fine? Ties go to the higher t. Paths the labels
  can't judge are skipped. A path the model can't judge counts as rejected.
- **Main model:** `runs/bruinml/train/main` (fisheye training). `flat` gets its own threshold the same way.
- **Report, per clip:** walkable IoU; bad top paths caught; good top paths wrongly rejected; how often the
  path finally driven is off, by the labels, with and without the checker. First 3 m, 0.56 m wide robot.
- Five clips, so no p-values. The epoch was picked on street photos, never on these clips.

## Round two (written Dec 19, 2026, after round one's scores, before training)

Round one was weak in shade and at night. Both show up on the two threshold clips, so fixing them is fair. A metal
grate on the reported clip `b0ea7957` also failed: that was seen on a reported clip, so nothing is added for it.

- **Recipes, two seeds each:** `main` (round one's), `harsh` (adds shade, night, motion blur), `harsh_mix`
  (the same, with only half the photos fisheye-warped, since flat training did better on the night clip).
- **Pick the recipe** with the best balanced accuracy on the two threshold clips, averaged over its two seeds.
  Use `eval_model.py --tune-only`, which hides the reported clips. Only then score the reported clips.
- **Report both seeds** of the picked recipe next to both seeds of `main`, even if it got worse.
- The reported clips were already scored once in round one, so they are no longer fully unseen. Say so.

## The results table (written Dec 20, 2026, before running SAM 2 on these frames)

- **Masks compared:** none; SAM 2 (VoroNav's `Sam2Floor`, one image at a time); the trained `harsh_mix` model, both
  seeds shown; the hand labels, as the best case.
- **SAM 2 gets tuned too.** Eight settings: tiny or small; SAM's top-scoring mask or the largest one that fits the
  clicks; VoroNav's default clicks, or the same with the two "not floor" clicks moved from the lens's black corners to
  the sky (30% and 70% across, 10% down). Pick by balanced accuracy on the two threshold clips, as for our model.
- **Three rules per mask:** *strip* (both sides and the centre of the robot stay on walkable pixels; fall back to the
  next-ranked passing path), *clearance, next* and *clearance, widest*. The headline is *clearance, widest*.
- **Conditions:** right goal; goal 90 deg off, left and right averaged; GPS 10 m off, left and right averaged.
- **False alarms:** how often the path a human drove is rejected, on every 5th frame that has 4 s of future.
- **Numbers:** percent of frames per clip, averaged over the three reported clips. Per clip in a second table.
- **Speed:** median ms per frame on the Mac, mask and checker apart. Not a claim about robot hardware.
