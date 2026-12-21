# PlanCheck

**When FlowPilot's goal points the wrong way, its top path often leaves the sidewalk. A small camera check catches most of
those paths, using a segmentation model trained for this, and runs as a C++ ROS 2 node in under 3 ms.**

[FlowPilot](https://arxiv.org/abs/2606.12603) is a sidewalk navigation policy from UCLA. From a front camera, GPS and a
route, it proposes six ranked 4-second paths, and the robot drives the first. Nothing in the `flowpilot` package checks
those paths against what the camera sees: the [ONNX guide](https://github.com/VAIL-UCLA/visnavkit/blob/dev/docs/flowpilot_dst_onnx.md)
leaves "reject plans that collide" to the user. PlanCheck measures where the paths go wrong, then tries that check.

**[Watch the 60-second summary](https://drive.google.com/file/d/1d4Zprn5xkSA5no0yISw6IHtXRLELVvAi/view?usp=sharing)** (diagrams and results only).

![FlowPilot with its goal turned](docs/figures/wrong_goal.png)

## What I found

1. **GPS drift barely matters.** With the reported position 10 m off sideways, the top path moved more than 0.3 m in only 3-7%
   of frames, and it left the walkable area no more often than with no error (8-9% of frames).
2. **A goal turned 60° or less stays close to that 8% baseline (4-11% of frames). At 90° it breaks:** the top path leaves the walkable area in 41% (left) and 35%
   (right) of frames, against 8% with the right goal. Every clip shows it.
3. **A safe path is usually still there.** In 52 of the 57 frames where the top path failed at 90°, another of the six passed.
   So a check can switch paths rather than just stop.
4. **The check works, with a trained mask.** On three clips held out from all tuning, with the goal 90° off, the path driven
   leaves the walkable area in 12-14% of frames instead of 40%, and the robot stops in 6-11%. With the right goal it stops
   in 4-13% of frames.
5. **SAM 2 draws better masks, but makes a worse check here.** Its masks match the labels better (IoU 0.83 against 0.77-0.79),
   but it is about 34 times slower, and it stops in 40% of frames when nothing is wrong. It cuts out manhole covers and
   cracks, and one blocked speck rejects a path.

![Which mask the checker uses](docs/figures/comparison.png)

**How often does a goal point 90° wrong?** Rarely. The route tracker locks on to the nearest street when it starts. Started
anywhere on the five full routes with a 10 m GPS error, it gives a goal more than 60° wrong in 0.7% of starts (3.9% at 15 m,
mostly on one route with tight turns). This is a test of the policy's limits, not a measure of everyday risk.

## How it works

![The checker on one frame](docs/figures/example.png)

1. **Walkable ground.** An LR-ASPP MobileNetV3 segmentation model marks each pixel walkable or not. It was trained on 850
   street photos from [Sidewalk Semantic](https://huggingface.co/datasets/segments/sidewalk-semantic), warped to look like the
   robot's fisheye lens and darkened or shaded to look like night and shade. Training took about 4 minutes on an RTX 4000 Ada.
2. **Ground grid.** Each cell of a 5 m by 6 m grid on the ground is projected into the fisheye image to read the mask, using
   FlowPilot's published camera model. Cells the camera can't see stay unknown and are never called safe.
3. **Room to spare.** [VoroNav](https://github.com/winxonn44/voro-navi-system)'s jump-flooding engine gives every cell its
   distance to the nearest edge. A path passes if a 0.56 m wide robot stays on walkable ground for the first 3 m.
4. **Choice.** A passing top path is always kept, and so is a path where the policy plans to stop. Otherwise the checker takes
   the passing path with the most room, or stops.

## Results

All numbers are in [docs/TABLE.md](docs/TABLE.md), with more detail and the losing hypotheses in
[docs/RESULTS.md](docs/RESULTS.md). The truth is 75 frames I labeled by hand, 15 from each of FlowPilot's five sample clips,
following [docs/LABELING.md](docs/LABELING.md).

| Mask the checker uses | Walkable IoU | Goal 90° off: off / stop | Right goal: off / stop | Time per frame (MacBook Air) |
|---|---|---|---|---|
| No check | - | 40% / 0% | 4% / 0% | - |
| SAM 2 small | 0.83 | 11% / 42% | 0% / 40% | 442 ms |
| Trained model, two training runs | 0.79, 0.77 | 14%, 12% / 6%, 11% | 4%, 4% / 4%, 13% | 13 ms |
| Hand labels (best case) | 1.00 | 0% / 3% | 0% / 0% | - |

*Off*: the path driven leaves the labeled walkable area. *Stop*: the checker found no passing path. Mean of the three
reported clips. The other two clips, one in shade and one at night, were used to pick thresholds, settings and training
recipes, and were chosen before any result was seen ([docs/EVAL_PLAN.md](docs/EVAL_PLAN.md)).

**The ROS 2 node** ([ros2/](ros2/README.md)) is the same checker in C++20, linking VoroNav's C++ core. It gives the same choices
and margins as the Python version, bit for bit, on all 22,650 test paths. 1,125 frames replayed through ROS from a bag gave
1,125 matching choices. A median check takes 2.8 ms, and a missing or malformed input means STOP.

## What this doesn't show

- **Five clips.** Frames from one clip look alike, so this is five samples, not 1,125. No p-values.
- **Replay, not driving.** The robot never reacts to the checker, so these are paths flagged, not accidents avoided.
- **The reported clips were seen twice.** After the first trained model, I looked at its mistakes on them once. One failure
  seen there, on a metal grate, was deliberately not trained for.
- **Static ground only.** People are marked unknown, and nothing predicts where they'll move.
- **FlowPilot may have been trained on these clips**, and only the smallest FlowPilot model was run.
- **The check is strict.** One blocked speck in the path rejects it, which is what hurts SAM 2. Ignoring small blobs would
  help, but was only looked at after scoring, so it isn't a result.

## Related work

Checking a learned policy's paths against a map of where it can drive isn't new.
[SaferPath](https://arxiv.org/abs/2603.01898) refines ViNT and NoMaD paths with a traversable-area map, and
[NaviDiffusor](https://arxiv.org/abs/2504.10003) steers a diffusion policy with scene costs. [MOSU](https://arxiv.org/abs/2507.04686)
uses image segmentation for traversability in long-range outdoor navigation. From the same lab as FlowPilot,
[WalkOCC](https://arxiv.org/abs/2606.19122) predicts 3D occupancy from one camera on sidewalk robots, a far richer picture than
this 2D check. [WayTrace](https://arxiv.org/abs/2611.05129) turns web-map directions into robot paths. What PlanCheck adds is an
open, measured stress test and check for FlowPilot on real sidewalk video.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                                          # unit tests, no downloads
VORONAV=<voro-navi-system checkout> scripts/reproduce.sh  # every number in docs/TABLE.md
ros2/test.sh                                              # the C++ node against Python, in Docker
```

`reproduce.sh` makes only what's missing. It needs a local [FlowPilot](https://github.com/VAIL-UCLA/FlowPilot) checkout, the
`flowpilot-dst-small` weights and, for the SAM 2 row, a VoroNav checkout with SAM 2 set up. Training needs a GPU:
`scripts/run_bruinml.sh` and `scripts/run_round2.sh` are what ran.

## Data and licences

- **This code** is MIT licensed: see [LICENSE](LICENSE). That covers the code, labels, figures and results, not the
  data and weights below.
- **FlowPilot's clips have no licence file**, so this repository holds no frames from them. The figures are drawn from results
  and from my own labels, and no video frame appears anywhere.
- **FlowPilot's weights** are Apache 2.0. They are downloaded, never committed.
- **Sidewalk Semantic** is CC BY-NC 4.0 (non-commercial) and gated: accept its terms on Hugging Face yourself. None of its
  images are committed. The trained model was learned from it, so its weights aren't published either.
