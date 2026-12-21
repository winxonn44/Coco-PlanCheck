#!/usr/bin/env bash
# Everything, start to finish, inside tmux: install, wait for the GPU, train. Survives a lost connection.
# Usage: start_bruinml.sh [pid of an install already running]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs .tmp
export TMPDIR="$PWD/.tmp"  # keep temporary files in our folder too
if [[ -n "${1:-}" ]]; then while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
for try in 1 2 3; do  # does nothing new if the install is already complete
  if bash scripts/setup_bruinml.sh > runs/setup.log 2>&1; then echo "$(date '+%F %T') setup ok" >> runs/setup.log; break; fi
  echo "setup try $try failed" >> runs/setup.log
  (( try < 3 )) || exit 1
  sleep 60
done
bash scripts/queue_bruinml.sh 2>&1 | tee runs/queue.log
