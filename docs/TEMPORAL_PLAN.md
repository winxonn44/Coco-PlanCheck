# Phase 2 rules: a vote across frames (written Dec 25, 2026, before any vote code exists)

**Question.** Can about a second of memory make the check raise fewer false alarms, without letting more bad paths
through? Earlier ground grids are shifted by the robot's own motion into the current frame, then combined.

## Frames

- **Tuning:** the two threshold clips, `3e025efc` and `c7d48ccc`, with their 30 original labels.
- **Fresh test set:** frames 29, 50, 93, 115, 158, 179, 222, 243, 286 and 308 of the three reported clips, 30 in all,
  labeled by hand from the picture alone. They were picked by a rule (`test_frames` in `run_policy.py`): midway between the
  original labels, thinned evenly to 10. New moments, not new streets.
- **Human-path check:** every 5th frame, 64 per clip. It needs no labels: a person drove there, so a rejection is a
  false alarm.

## Measures

1. **Main: human-driven paths rejected**, on the reported clips. Phase 1 already gave the no-vote numbers: 4% and 11% for
   the trained model's two seeds, 44% for SAM 2.
2. **Guard: path driven is off with the goal 90 deg wrong**, on the fresh test set. It may rise by at most 2 points.
3. **Also reported:** stops with the right goal and at 90 deg on the fresh set; how many frames until a new obstacle shows;
   paths that can be checked only thanks to memory; ms per frame.

Why the human path is the main measure, and not false stops: with the right goal the trained model stopped wrongly in just 2 and
6 of the 45 original frames, nearly all in one clip. Thirty fresh frames can't show a halving of that.

## Picking the vote, on the tuning clips only

- **Candidates:** no vote; majority; average probability (trained model only); one-way (the past may only clear small
  blocked blobs). Windows of 5, 10 and 20 frames, strides 1 and 2, each with and without the added-floor gate.
- **Allowed** only if off at 90 deg is at most 2 points above no vote, and a new obstacle 0.4 m wide shows within 5 frames (0.25 s).
- **Pick** the allowed one that rejects the fewest human-driven paths, averaged over both clips and both seeds. Ties go to the
  shorter window. SAM 2 gets its own pick, by the same rule.
- **Gate:** if the pick doesn't cut human-path rejections by at least a quarter, relative, stop and write that up.

## Order

1. These rules. 2. The labels and the no-vote baseline on the fresh set (`scripts/score_test.py`). 3. Vote code. 4. Tuning.
5. One look at the fresh set and the reported clips, reported win or lose. The git history shows this order.

## Frozen from phase 1

Both trained models at threshold 0.30, SAM 2 `small/top_score/default`, clearance rule with the widest fallback, first 3 m, robot
0.56 m wide.

## Limits

Five clips in all, three reported. Fresh frames are about half a second from ones already seen, and the human-path numbers for the
reported clips were known before this phase. Frame times are uneven on three clips (gaps from 0.2 to 143 ms), so frames are
lined up by recorded position, never by assuming 20 Hz.
