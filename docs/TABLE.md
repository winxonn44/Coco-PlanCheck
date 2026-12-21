<!-- Made by scripts/reproduce.sh. Don't edit by hand. -->
# Results

Mean of the three reported clips, 15 labeled frames each, first 3 m, robot 0.56 m wide. Headline rule: clearance, widest.

*Off*: the path driven leaves the labeled walkable ground. *Stop*: the checker found no passing path.

| Mask | Walkable IoU | Right goal: off / stop | Goal 90° off: off / stop | GPS 10 m off: off / stop | Bad paths caught (90°) | Good paths rejected (right goal) | Human path rejected |
|---|---|---|---|---|---|---|---|
| No check | – | 4% / 0% | 40% / 0% | 8% / 0% | – | – | – |
| SAM 2 (small/top_score/default) | 0.83 | 0% / 40% | 11% / 42% | 4% / 41% | 30/36 | 18/43 | 44% |
| Trained model, seed 0 | 0.79 | 4% / 4% | 14% / 6% | 8% / 4% | 26/36 | 2/43 | 4% |
| Trained model, seed 1 | 0.77 | 4% / 13% | 12% / 11% | 8% / 9% | 28/36 | 6/43 | 11% |
| Hand labels (best case) | 1.00 | 0% / 0% | 0% / 3% | 0% / 0% | 36/36 | 0/43 | 7% |

Human path: every 5th frame, 64 per clip; for the hand labels, only the 15 labeled frames.

## The three rules

Goal 90° off, off / stop:

| Mask | strip | clearance, next | clearance, widest |
|---|---|---|---|
| SAM 2 (small/top_score/default) | 12% / 18% | 10% / 42% | 11% / 42% |
| Trained model, seed 0 | 18% / 3% | 17% / 6% | 14% / 6% |
| Trained model, seed 1 | 16% / 9% | 14% / 11% | 12% / 11% |
| Hand labels (best case) | 7% / 2% | 0% / 3% | 0% / 3% |

## Per clip

Each cell: walkable IoU; goal 90° off, off / stop. Clips marked * set the thresholds and are not in the means above.

| Mask | 0973fd34 | 3e025efc* | b0ea7957 | c7d48ccc* | d2689465 |
|---|---|---|---|---|---|
| No check | 47% / 0% | 30% / 0% | 53% / 0% | 40% / 0% | 20% / 0% |
| SAM 2 (small/top_score/default) | 0.77; 20% / 43% | 0.80; 7% / 27% | 0.82; 7% / 50% | 0.76; 3% / 23% | 0.89; 7% / 33% |
| Trained model, seed 0 | 0.79; 17% / 0% | 0.77; 23% / 0% | 0.71; 17% / 17% | 0.68; 7% / 37% | 0.86; 10% / 0% |
| Trained model, seed 1 | 0.78; 20% / 0% | 0.65; 10% / 43% | 0.65; 7% / 33% | 0.66; 13% / 30% | 0.86; 10% / 0% |
| Hand labels (best case) | 1.00; 0% / 7% | 1.00; 0% / 0% | 1.00; 0% / 3% | 1.00; 0% / 7% | 1.00; 0% / 0% |

## Settings and speed

- SAM 2 setting `small/top_score/default`, threshold-clip balanced accuracy 0.779.
- Trained model, seed 0: threshold 0.30, threshold-clip balanced accuracy 0.747.
- Trained model, seed 1: threshold 0.30, threshold-clip balanced accuracy 0.696.
- Median per frame on a MacBook Air: trained model 15 ms on the CPU, 8 ms on its GPU; SAM 2 442 ms on mps; checker 23.4 ms for six paths.
- Five clips from one dataset, replayed. The robot never reacts, so these are paths flagged, not accidents avoided.
