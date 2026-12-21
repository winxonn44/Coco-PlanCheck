#!/usr/bin/env bash
# Build the ROS 2 node and check it against Python: every saved path without ROS, then bad inputs and a full
# replay through the live node. Needs Docker, and runs/ros/*.bin from scripts/export_replay.py.
set -euo pipefail
cd "$(dirname "$0")/.."
for s in model sam2 labels random; do [[ -s runs/ros/$s.bin ]] || { echo "missing runs/ros/$s.bin: run scripts/export_replay.py"; exit 1; }; done
docker build -q -t plancheck-ros ros2
in_ros() { docker run --rm -v "$PWD/runs/ros:/data" plancheck-ros bash -c "source /ws/install/setup.bash; cd /ws/install/plancheck_node/lib/plancheck_node; $1"; }
in_ros 'for s in model sam2 labels random; do ./check_file /data/$s.bin /data/$s.out > /dev/null & done; wait'
"${PY:-.venv/bin/python}" -B scripts/compare_cpp.py
in_ros './replay.py faults && ./replay.py bag /data/model.bin /tmp/bag && ./replay.py check /tmp/bag /data/model.npz'
echo "speed, one at a time:"
in_ros './check_file /data/model.bin /tmp/out 5'
