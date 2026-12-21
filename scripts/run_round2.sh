#!/usr/bin/env bash
# Round two on the BruinML server: started by queue_bruinml.sh once the GPU is free. See docs/EVAL_PLAN.md.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "${CONDA_DEFAULT_ENV:-}" == "plancheck" ]] || { echo "Run 'conda activate plancheck' first."; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if (( used > 2000 )); then echo "Someone is using the GPU (${used} MiB). Try again later."; exit 1; fi
export PYTHONPATH=src TORCH_HOME="$PWD/.torch"
mkdir -p runs/round2
date > runs/round2/started.txt
train() { nice -n 10 python -m plancheck.train --config "configs/$1.yaml" --seed "$2" --out "runs/round2/$3" 2>&1 | tee "runs/round2/$3.log"; }
train harsh 0 harsh_s0
train harsh_mix 0 harsh_mix_s0
train harsh 1 harsh_s1
train harsh_mix 1 harsh_mix_s1
train train 1 main_s1
date > runs/round2/finished.txt
echo "Round two finished."
