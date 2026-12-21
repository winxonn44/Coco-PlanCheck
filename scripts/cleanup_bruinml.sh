#!/usr/bin/env bash
# Run from your Mac, after the results are copied back. Removes only what this project created.
set -euo pipefail
cd "$(dirname "$0")/.."
for run in train/main train/flat round2/harsh_s0 round2/harsh_s1 round2/harsh_mix_s0 round2/harsh_mix_s1 round2/main_s1; do [[ -s runs/bruinml/$run/model.pt ]] || { echo "No local copy of $run yet; not cleaning."; exit 1; }; done
ssh -S ~/.ssh/plancheck.sock -o ControlMaster=no -o BatchMode=yes -T bruinml '
  tmux kill-session -t plancheck 2>/dev/null
  ~/miniconda3/bin/conda env remove -y -q -n plancheck
  rm -rf ~/plancheck
  ls -d ~/plancheck ~/miniconda3/envs/plancheck 2>/dev/null; grep plancheck ~/.conda/environments.txt; tmux ls; pgrep -af "[p]lancheck[./]" || echo "nothing of ours left"'
