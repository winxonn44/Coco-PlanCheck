#!/usr/bin/env bash
# Runs on the BruinML server, inside tmux, with this project's own conda environment active.
# Shared machine: no sudo, nothing outside ~/plancheck, and it waits if the GPU is busy.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "${CONDA_DEFAULT_ENV:-}" == "plancheck" ]] || { echo "Run 'conda activate plancheck' first."; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if (( used > 2000 )); then echo "Someone is using the GPU (${used} MiB). Try again later."; exit 1; fi
export PYTHONPATH=src TORCH_HOME="$PWD/.torch"  # keep downloads in our folder, not the shared cache
mkdir -p runs
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee runs/gpu.txt
python -m plancheck.train --config configs/overfit.yaml --out runs/train/overfit 2>&1 | tee runs/overfit.log
python - <<'PY'
import json
iou = json.load(open("runs/train/overfit/info.json"))["best"]["val_iou"]
assert iou > 0.95, f"overfit test failed: IoU {iou:.3f}"
PY
python -m plancheck.train --config configs/train.yaml --out runs/train/main 2>&1 | tee runs/main.log
python -m plancheck.train --config configs/train_flat.yaml --out runs/train/flat 2>&1 | tee runs/flat.log
echo "All runs finished."
