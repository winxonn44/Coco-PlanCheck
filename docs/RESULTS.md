# Results so far

## Wrong goals push FlowPilot off the sidewalk, and it usually has a better path

Graded on 75 hand-labeled frames (5 clips), first 3 m. "Off" means part of a 0.56 m wide robot leaves
the labeled walkable ground. "Far off" means by more than 0.3 m. Percentages are means over clips.

| Goal swung to the | 90 left | 60 left | 30 left | right goal | 30 right | 60 right | 90 right | 180 |
|---|---|---|---|---|---|---|---|---|
| Top path off, % | **41** | 9 | 11 | 8 | 7 | 4 | **35** | 13 |
| Top path far off, % | **24** | 1 | 1 | 1 | 1 | 1 | **25** | 11 |
| Top path out of view, % | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 48 |
| Checker would stop, % | 4 | 3 | 1 | 1 | 1 | 1 | 3 | 0 |

- **8% is the noise floor.** The path a human actually drove is also "off" in 6 of 75 frames (8%).
- **Every clip shows it** at 90 degrees, on at least one side: 33-60% of frames.
- **A safe choice was there.** At 90 degrees the top path was off in 57 frames, and another of the six
  passed in 52 of them (91%).
- **GPS drift up to 10 m stays at the noise floor:** 8-11% off.
- **With the goal behind it, FlowPilot often plans to reverse** (48% of frames), up to about 5 m, where a
  front camera can't see. The checker never calls that safe.
- **Which fallback?** The roomiest passing path ended a little closer to the human's path than the
  next-ranked one at 90 degrees (0.88 vs 0.91 m, and 1.39 vs 1.59 m). Too small to claim on 5 clips.
- **At 5 m** the pattern holds (69% and 57% at 90 degrees), but the floor is 25%, so 3 m is the headline.

**Not shown yet:** this checker reads the hand labels, so it's the best case. The real test uses a
trained model's mask. This is also replay, so these are paths flagged, not accidents avoided.

Raw output: `grade_3m.txt`, `grade_5m.txt`, from `scripts/grade.py`.

## The C++ ROS 2 node gives the same answers as Python

`ros2/test.sh` checks all of this; output in `ros_check.txt`. ROS 2 Jazzy in Docker, on the Mac.

- **Same answers:** on 3,775 frames (22,650 paths) every choice matches and every margin is identical to the last bit.
  That covers our model's masks, SAM 2's, the hand labels, and 400 random masks made to provoke differences.
- **Through ROS:** 1,125 saved frames from all five clips, replayed from a bag at 32 per second, gave 1,125 choices, none
  different from Python's.
- **Bad input means STOP:** a missing mask (after 0.2 s), a wrong size, encoding or value range, a path with a NaN, or no
  paths at all.
- **Speed:** median 2.8 ms per check (99th percentile 3.5), against 16-22 ms for the Python version. Inside the node, during
  the replay, 3.9 ms (6.2).
- **Not covered:** the node takes the mask as input and doesn't run the segmentation model. Nothing has run on a robot or on
  robot hardware, and TensorRT hasn't been timed.

## The full comparison: SAM 2 has the better masks, the trained model is the more usable check

Every number is in `TABLE.md`, rebuilt by `scripts/reproduce.sh`. Rules fixed beforehand in `EVAL_PLAN.md`. Means of
the three reported clips:

| Mask | Walkable IoU | Goal 90 deg off: off / stop | Right goal: off / stop | Human path rejected | Mask time, Mac |
|---|---|---|---|---|---|
| No check | - | 40% / 0% | 4% / 0% | - | - |
| SAM 2 small | **0.83** | 11% / 42% | 0% / **40%** | 44% | 442 ms |
| Trained model, seed 0 / 1 | 0.79 / 0.77 | 14 / 12% off, 6 / 11% stop | 4 / 4% off, 4 / 13% stop | 4 / 11% | **13 ms** |
| Hand labels (best case) | 1.00 | 0% / 3% | 0% / 0% | 7% | - |

- **Hypothesis 4 lost.** SAM 2 does not leak onto the road here. Its masks fit the labels better than ours, most of all
  on the night clip (0.76 vs 0.68 / 0.66), and it needed no training.
- **Yet it makes a poor check with this checker:** with nothing wrong, it stops in 40% of frames. Looked into after
  scoring: SAM 2 cuts out manhole covers, stains and dark cracks, and one blocked speck in the path rejects it. Filling
  blobs under 30 pixels takes the stops from 40% to 29%, under 300 pixels to 22%. So part of the gap is our
  checker's strictness, not SAM 2. This was seen on the reported clips, so it's an explanation, not a result.
- **Our model's real advantages** are speed (about 34 times faster on the same Mac, CPU against SAM 2 on the GPU) and a
  check that rarely stops for nothing.
- **Hypothesis 6, a tie.** Widest fallback against next-ranked, goal 90 deg off: 14 vs 17% and 12 vs 14% off for our
  model, 11 vs 10% for SAM 2. One to three frames of 90.
- **Strip against clearance:** the strip rule stops less (SAM 2: 18 vs 42%) and lets slightly more through.
- **GPS 10 m off:** no check 8% off, our model 8%, SAM 2 4% with 41% stops. The trained check doesn't help there.

## Round two: shade and night training cut the false stops

Three recipes, two seeds each, 60 epochs on the RTX 4000 Ada. Rules fixed beforehand in `EVAL_PLAN.md`.
On the two threshold clips, balanced accuracy was 0.593 (`main`, round one's recipe), 0.687 (`harsh`) and **0.721
(`harsh_mix`)**, so `harsh_mix` was picked. The three reported clips, first 3 m, seed 0 / seed 1:

| | Round one's recipe | `harsh_mix` |
|---|---|---|
| Walkable IoU | 0.75 / 0.73 | **0.79 / 0.77** |
| Right goal: good top paths wrongly rejected, of 43 | 12 / 13 | **2 / 6** |
| Human-driven path rejected, of 45 | 15 / 15 | **2 / 6** |
| Goal 90 deg wrong: path driven is off, without the check | 40% | 40% |
| ... with the check | **9% / 11%** | 14% / 12% |
| ... the robot stops instead | 28% / 28% | **6% / 11%** |
| Bad top paths caught, of 36 | **30** / 28 | 26 / 28 |

- **The gain is usefulness, not safety.** It stops and rejects far less, and lets slightly more bad paths through.
- **Night** (`c7d48ccc`, a threshold clip, so not a reported result): IoU 0.31 / 0.35 -> 0.68 / 0.66.
- **Where it still misses:** `d2689465`, 3 of 6 bad top paths caught, the same as round one.
- **With the right goal** the check changes nothing on these clips: 4% off with and without it.
- Limits: five clips; the reported ones had been scored once before; both `harsh_mix` thresholds landed on 0.30, the
  lowest value allowed, so a lower one might do better; seeds differ noticeably (2 vs 6 wrong rejections).

Raw output: `round2_tuning.txt`, `round2_final.txt`.

## First trained model: good in clear daylight, not ready elsewhere

Rules fixed beforehand in `EVAL_PLAN.md`. LR-ASPP MobileNetV3, 60 epochs on an RTX 4000 Ada, trained on 850
street photos. The three reported clips, threshold 0.40 (set on the other two), first 3 m:

| | Fisheye training (main) | Flat training |
|---|---|---|
| Walkable IoU on robot frames (mean of 3 clips) | 0.75 | 0.72 |
| Goal 90 deg wrong: path driven is off, without the check | 40% | 40% |
| ... with the check | 9% | 5% |
| ... the robot stops instead | 28% | 42% |
| Bad top paths caught | 30 of 36 | 33 of 36 |
| Right goal: good top paths wrongly rejected | 12 of 43 | 19 of 43 |
| Human-driven path rejected | 15 of 45 | 21 of 45 |

- **Very uneven by clip.** Main IoU: `d2689465` 0.88, `0973fd34` 0.80, `b0ea7957` 0.57. Threshold clips:
  `3e025efc` 0.64, `c7d48ccc` (night) 0.31, where main stops in every frame.
- **Much of the safety comes from stopping**, so "off" must always be shown next to "stops".
- **By eye:** the masks line up with the image. Shade, night and a metal grate leave holes in the mask, and
  one hole in the path is enough to reject it.
- **Fisheye training** gives a slightly better IoU and fewer wrong rejections on these clips, but not on the
  night clip (0.31 vs 0.43). One seed and five clips: not a claim yet.
- **Street-photo validation** IoU was 0.862 (main) and 0.871 (flat). Don't compare those two: each was scored
  on its own version of the photos.

Raw output: `eval_model.txt`, from `scripts/eval_model.py`.

## FlowPilot barely reacts to GPS error on these clips

`flowpilot-dst-small`, 5 clips, 15 frames each (8 for the last two rows). Only the reported pose changes.
"Moved" means the top path is more than 0.3 m sideways of its no-error position, 3 m out. Mean of clips.

| Error added | Frames moved | Largest move |
|---|---|---|
| 2 m sideways | 0-1% | 0.56 m |
| 5 m sideways | 1-7% | 0.57 m |
| 10 m sideways | 3-7% | 0.92 m |
| 10 m along the route | 0-2% | 0.56 m |
| Heading off by 30 deg | 2-8% | 0.58 m |
| Heading off by 90 deg (control) | 50% | 2.77 m |

The control shows that the model does read its goal. Raw output: `pose_error_response.txt`.

**Where it did break.** If the route tracker *starts* from a position 10 m off, it can lock on to the
wrong street. On clip `0973fd34` it jumped 155 m, the goal pointed backwards, and the top path's mean
gap to the human's path went from 0.32 m to 3.66 m. Seeding the tracker with the true position fixes it.

Limits: five clips, not 75 samples. The error is constant, the robot never reacts (replay), only the
smallest model was run, and FlowPilot may have trained on these clips. "Moved"
doesn't mean "left the sidewalk".

## Wrong-direction goals do break it, between 60 and 90 degrees

The route is turned around the robot, as if it were on the wrong street. 5 clips, 15 frames each.
"Off" means more than 0.3 m from the path picked with the right goal, 3 m out. Mean of clips.

| Goal swung to the | 90 left | 60 left | 30 left | 30 right | 60 right | 90 right | 180 |
|---|---|---|---|---|---|---|---|
| Top path off, % | 51 | 9 | 1 | 7 | 12 | 49 | 59 |
| All six paths off, % | 4 | 0 | 0 | 0 | 3 | 9 | 9 |

When the top path goes wrong, another of the six is usually still near the normal one. "Off" doesn't
mean unsafe: that needs labels. Raw output: `wrong_goal.txt`.

**How often would this happen?** Rarely. Starting the route tracker anywhere on the five full routes
with a 10 m GPS error gives a goal more than 60 degrees wrong in 0.7% of starts, and 15 m in 3.9%.
Route `0973fd34`, with tight turns, is worst at 28% for 15 m. Considering only points where the route
runs the way the robot faces cuts the totals to 0.4% and 2.7%. Raw output: `route_lock.txt`.

## Clearance check on synthetic scenes

`sim_clearance_3m.txt` and `sim_clearance_5m.txt`: 1,000 scenes each, from `scripts/sim_clearance.py --scenes 1000`.
