#!/usr/bin/env bash
# Segment a photo with SAM3 on 7a72 and fetch mask + cutout back.
# Committed version of the inline SAM3 invocation.
#
# Usage: scripts/run_sam3.sh <local_photo.png> <text_prompt> <local_out_dir>
# Example: scripts/run_sam3.sh elephant/tribe/photo_elephant_full.png elephant elephant/sam
#
# Requires on ath-ms-7a72: official SAM3 repo at ~/sam3 (editable install, venv
# ~/sam3/.venv, torch 2.7.1+cu126), the Pascal patch applied to
# sam3/perflib/fused.py (see scripts/sam3_pascal_fused.patch), and the segment
# script at ~/ascii-tribe-sam/segment_arg.py (== scripts/sam3_segment.py here).
# HF gate for facebook/sam3 must be accepted (token present on the box).
set -euo pipefail
PHOTO="$1"; PROMPT="$2"; OUTDIR="$3"; HOST=ath-ms-7a72
mkdir -p "$OUTDIR"
# ensure the segment script is present on the box (idempotent)
scp -q scripts/sam3_segment.py "$HOST:~/ascii-tribe-sam/segment_arg.py"
scp -q "$PHOTO" "$HOST:/tmp/atl_seg.png"
ssh "$HOST" "cd ~/ascii-tribe-sam && /home/ath/sam3/.venv/bin/python segment_arg.py \
  /tmp/atl_seg.png '$PROMPT' /tmp/atl_seg 2>&1" | grep -E "scores|coverage|saved|Error|Traceback" | tail -3
scp -q "$HOST:/tmp/atl_seg_mask.png"   "$OUTDIR/${PROMPT}_mask.png"
scp -q "$HOST:/tmp/atl_seg_cutout.png" "$OUTDIR/${PROMPT}_cutout.png"
echo "fetched mask + cutout into $OUTDIR"
