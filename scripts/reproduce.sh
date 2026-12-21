#!/usr/bin/env bash
# One command for every number in docs/TABLE.md. Makes only the runs that are missing, then the table.
#   VORONAV=<your voro-navi-system checkout, with SAM 2 set up> [FLOWPILOT=<FlowPilot checkout>] scripts/reproduce.sh
# Training isn't repeated here: that needs a GPU (scripts/run_bruinml.sh, scripts/run_round2.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
FLOWPILOT="${FLOWPILOT:-../FlowPilot-main}"
PY="${PY:-.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}src"
have() { [[ $(ls $1 2>/dev/null | wc -l) -eq $2 ]]; }
sam() { "${VORONAV:?set VORONAV to your voro-navi-system folder}/.venv/bin/python" -B scripts/sam2_masks.py --voronav "$VORONAV" "$@"; }

for run in harsh_mix_s0 harsh_mix_s1; do [[ -s runs/bruinml/round2/$run/model.pt ]] || { echo "missing trained model $run"; exit 1; }; done
have "runs/label_frames/*.png" 75 || { echo "missing runs/label_frames"; exit 1; }
have "runs/wrong_goal/*.npz" 5 || "$PY" -m plancheck.run_policy --flowpilot "$FLOWPILOT" --kind yaw --shifts -90 -60 -30 0 30 60 90 180 --out runs/wrong_goal
have "runs/policy/*.npz" 5 || "$PY" -m plancheck.run_policy --flowpilot "$FLOWPILOT" --kind side --shifts -10 -5 -2 0 2 5 10 --out runs/policy
have "runs/driven_frames/*.npz" 5 || "$PY" scripts/driven_frames.py --flowpilot "$FLOWPILOT"
have "runs/sam2/labeled_*.npz" 2 || sam
"$PY" scripts/make_results.py --pick-sam
pick=$(cat runs/sam2/pick.txt)
[[ -s runs/sam2/driven.npz && "$(cat runs/sam2/driven_pick.txt 2>/dev/null)" == "$pick" ]] || { sam --pick "$pick"; echo "$pick" > runs/sam2/driven_pick.txt; }
"$PY" scripts/make_results.py
