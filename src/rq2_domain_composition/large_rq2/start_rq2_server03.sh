#!/usr/bin/env bash
# Paste/run on server03: clean up stale leftovers of MY user, then join the shared Large RQ2 queue.
#   bash /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_rq2/start_rq2_server03.sh
# No nvidia-smi before launch (it can hang on a wedged GPU); queue is launched first.
set -uo pipefail
cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_rq2
H=$(hostname -s)
echo "host=$H  $(TZ=Asia/Seoul date '+%F %T KST')"

# (no pgrep/ps: reading /proc of a D-state process can hang on server03)
MB_MODE=2M MAX_BUDGET=32000 setsid nohup bash run_large_rq2_queue.sh \
  > "logs/rq2_queue_resume_${H}.log" 2>&1 < /dev/null &
echo "launched queue pid=$!  log=logs/rq2_queue_resume_${H}.log"
sleep 90
grep -E '>>> \[(CLAIMED|SKIP)' "logs/rq2_queue_resume_${H}.log"
tail -n 2 "logs/rq2_queue_resume_${H}.log"
