#!/usr/bin/env bash
# Run TRIBE v2 on each <name>.mp4 in a local dir, fetch the (T,20484) npy back.
# Committed version of the inline loop used in the cat/elephant runs.
#
# Usage:  scripts/run_tribe.sh <local_video_dir> <name1> [name2 ...]
# Example: scripts/run_tribe.sh elephant/tribe ascii_elephant photo_elephant \
#            ladder_500 ladder_200 ladder_100 ladder_50 ladder_23
#
# Requires: ssh ath-ms-7a72 reachable; lil-blue up (Parakeet ASR); the TRIBE
# venv at ~/tribe-local/.venv (torch 2.6.0+cu124). ~6 min/run cold (~50s/TR).
set -euo pipefail
DIR="$1"; shift
HOST=ath-ms-7a72
for name in "$@"; do
  echo "=== $name ==="
  scp -q "$DIR/$name.mp4" "$HOST:/tmp/atl_$name.mp4"
  ssh "$HOST" "cd ~/tribe-local && \
    TRIBE_PARAKEET_HOST=lil-blue PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    .venv/bin/python scripts/run_local_demo.py /tmp/atl_$name.mp4 \
    --npy-output /tmp/atl_$name.npy --output /dev/null 2>&1" | grep -E "Wrote|Error|Traceback" | tail -1
  scp -q "$HOST:/tmp/atl_$name.npy" "$DIR/${name}_tribe.npy"
  echo "fetched ${name}_tribe.npy"
done
echo "TRIBE batch done"
