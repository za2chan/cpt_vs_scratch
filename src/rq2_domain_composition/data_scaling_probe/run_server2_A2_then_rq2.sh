#!/usr/bin/env bash
# server02: finish remaining Scratch (A2) fixed-mask probe stages, then rejoin the Large RQ2 queue.
# run_arm_pipeline.sh skips finished work (stable/decay/eval), so stage 1 is a fast no-op.
# EVAL_GPU_WORKERS=4 (server03 OOM-killed TEP workers with 8).
set -uo pipefail
cd "$(dirname "$0")"
kst() { TZ=Asia/Seoul date '+%F %T KST'; }

echo ">>> [server2 chain] A2 probe START at $(kst)"
EVAL_GPU_WORKERS=4 TC_JOBS=12 bash run_arm_pipeline.sh A2
rc=$?
echo ">>> [server2 chain] A2 probe exit=${rc} at $(kst)"
if [[ $rc -eq 0 ]]; then
  /mnt/workspace/jaechan_lee/project/nomax_env/bin/python -u collect_and_summarize.py --update-manifest | head -5
fi

echo ">>> [server2 chain] Rejoining Large RQ2 queue at $(kst)"
cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_rq2
MB_MODE=2M MAX_BUDGET=32000 exec bash run_large_rq2_queue.sh
