#!/usr/bin/env bash
# One-time setup on the BruinML server: a conda environment for this project only. No sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda env list | grep -qE '^plancheck\s' || conda create -y -q -n plancheck python=3.12
conda activate plancheck
python -m pip install -q --no-cache-dir -e .
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('GPU ready:', torch.cuda.get_device_name())"
