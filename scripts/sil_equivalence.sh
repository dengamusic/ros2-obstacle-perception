#!/usr/bin/env bash
# SIL equivalence check on a KITTI bag: launch the stack, replay the bag, record outputs, compare with
# run_offline. Run inside the container (scripts/in_container.sh scripts/sil_equivalence.sh SEQ FIRST LAST).
set -euo pipefail
SEQ=${1:-00}; FIRST=${2:-0}; LAST=${3:-199}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/work/sil/s${SEQ}_${FIRST}_${LAST}"
SEQDIR=/storage/group/dataset_mirrors/01_incoming/SemanticKitti/sequences/$SEQ
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42} ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FASTRTPS_DEFAULT_PROFILES_FILE="$ROOT/src/os_bringup/config/fastdds_large_messages.xml"
mkdir -p "$W"
[[ -d "$W/input" ]] || python3 -m os_tools.kitti_to_bag --seq "$SEQ" --out "$W/input" --first "$FIRST" --last "$LAST" >/dev/null
rm -rf "$W/output" "$W/offline"
"$ROOT/install/os_core/lib/os_core/run_offline" --velodyne "$SEQDIR/velodyne" --out "$W/offline" \
  --params "$ROOT/src/os_bringup/config/perception.yaml" --first "$FIRST" --last "$LAST" --threads 16 2>/dev/null
# Own process groups, so shutdown reaches the component container and not just the launch process.
setsid ros2 launch os_bringup perception.launch.py > "$W/launch.log" 2>&1 &
LAUNCH=$!
trap 'kill -TERM -- -$LAUNCH -$RECORD 2>/dev/null || true' EXIT
setsid ros2 bag record -s mcap -o "$W/output" /perception/clusters /perception/obstacle_points > "$W/record.log" 2>&1 &
RECORD=$!
sleep 6  # discovery + lifecycle bring-up
grep -q "all nodes active" "$W/launch.log" || { echo "stack did not come up"; cat "$W/launch.log"; exit 1; }
# Half speed: the check is about equality, not throughput, so no scan may be dropped.
# --delay: give the player's publishers time to match the subscribers before the first scan.
ros2 bag play "$W/input" --clock 200 -r 0.5 --delay 2 > "$W/play.log" 2>&1
sleep 3
kill -TERM -- -$RECORD; wait $RECORD || true  # SIGINT is ignored by background jobs of a non-interactive shell
kill -TERM -- -$LAUNCH; wait $LAUNCH || true
cd "$ROOT/src/os_tools"
python3 -m os_tools.sil_equivalence --bag "$W/output" --offline "$W/offline" --times "$SEQDIR/times.txt" \
  --expect_frames $((LAST - FIRST + 1))
