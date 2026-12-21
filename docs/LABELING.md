# Labeling rules

Decide from the picture only. Never look at a model's mask or FlowPilot's path first, or we'd be
grading models with their own answers.

| Class | Use it for |
|---|---|
| **Walkable** | Sidewalk, curb ramps, crosswalks, and the strip of a driveway that the sidewalk crosses |
| **Blocked** | Holes inside the walkable area: tree wells, poles, bins, scooters, planters |
| **Unknown** | People and their feet, strong glare, anything you can't tell |
| *Not drawn* | Counts as blocked: road, grass, dirt, walls, parked cars, sky |

- Trace the ground edge carefully in the lower half. That's the part within 5 m of the robot.
- Far away, a rough edge is fine.
- Polygon order doesn't matter. Unknown always wins, then blocked, then walkable.
- The black lens corners are handled automatically.

## Log

- First pass: all 75 frames labeled. Originals kept in `runs/labels_v1`.
- 21 frames were sent back because sidewalk beside the shape was left out. They were picked by looking at
  the pictures, and by whether the human-driven path stayed on the label (66 of 75 did). This was done
  before any FlowPilot path was graded, so the results couldn't steer the choice.
- All 21 were fixed, plus one extra frame. The human-driven path then stayed on the label in 69 of 75.
- Where a shape ends just above the bottom edge, the sliver below it counts as unknown.
