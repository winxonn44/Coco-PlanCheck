#!/usr/bin/env bash
# Wait politely for the shared GPU, then train. Starts only after 10 quiet minutes in a row, so a short
# pause between someone's jobs doesn't count. Never stops or slows anyone else's work.
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate plancheck
quiet=0
while (( quiet < 10 )); do
  read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
  if (( mem < 2000 && util < 10 )); then quiet=$((quiet + 1)); else quiet=0; fi
  echo "$(date '+%F %T') gpu ${util}% ${mem} MiB, quiet minutes: ${quiet}/10" > runs/queue.txt
  sleep 60
done
bash "scripts/${1:-run_bruinml.sh}"
