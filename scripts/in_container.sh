#!/usr/bin/env bash
# Run a command inside the dev container with ROS 2 and this workspace sourced.
#   scripts/in_container.sh colcon build
# OP_SIF overrides the image (default: the CUDA/TensorRT image if built, else plain ROS 2 Jazzy perception).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIF="${OP_SIF:-/storage/user/deng/containers/ros2_obstacle_perception.sif}"
[[ -f "$SIF" ]] || SIF=/storage/user/deng/containers/ros_jazzy_perception.sif
exec apptainer exec --nv -B /storage --pwd "$ROOT" "$SIF" bash -c \
  'source /opt/ros/jazzy/setup.bash; [[ -f install/setup.bash ]] && source install/setup.bash; exec "$@"' _ "$@"
