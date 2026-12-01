#!/usr/bin/env bash
# Wait for the currently running Large experiment on THIS server to finish,
# then immediately start pulling jobs from run_large_rq2_queue.sh.
#
# Safe to launch on server01, server02, AND server03 right now:
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_rq2
#   nohup bash wait_and_run_rq2.sh > logs/wait_rq2_$(hostname -s).log 2>&1 < /dev/null &
#
# Optional env vars passed through to run_large_rq2_queue.sh:
#   MB_MODE=2M|1M   (default 2M)
#   MAX_BUDGET=32000|64000 (default 32000)
#   GPU=0           (default 0)
# Optional CLI args passed through as explicit job list (e.g. `bash wait_and_run_rq2.sh B:CPT B:SCR`).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

kst() { TZ=Asia/Seoul date '+%F %T KST'; }
HOST=$(hostname -s)
PATTERN='run_large_125_|run_cpt3e-4_|run_large_scratch_|train_large_125_fast\.py|train_large_wsd_fast\.py|train_large_scratch_wsd_fast\.py|eval_large_ckpt_fast\.py'

echo ">>> [wait_and_run_rq2] START on host=${HOST} (pid=$$) at $(kst)"
echo ">>> Watching for active Large jobs matching: ${PATTERN}"
echo ">>> Queue settings: MB_MODE=${MB_MODE:-2M} MAX_BUDGET=${MAX_BUDGET:-32000} GPU=${GPU:-0} args=($*)"

IDLE_STREAK=0
TICKS=0
while true; do
  # Exclude self ($$) and grep itself
  ACTIVE=$(pgrep -af "${PATTERN}" | grep -v "wait_and_run_rq2" | grep -v "pgrep" || true)
  if [[ -z "${ACTIVE}" ]]; then
    IDLE_STREAK=$((IDLE_STREAK + 1))
    echo ">>> [$(kst)] No active Large job detected (idle check ${IDLE_STREAK}/2)"
    if [[ "${IDLE_STREAK}" -ge 2 ]]; then
      break
    fi
    sleep 30
  else
    IDLE_STREAK=0
    if (( TICKS % 20 == 0 )); then
      GPU_STAT=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo "n/a")
      FIRST_PROC=$(echo "${ACTIVE}" | head -n 1 | cut -c1-120)
      echo ">>> [$(kst)] Still waiting... gpu=[${GPU_STAT}] active=[${FIRST_PROC}]"
    fi
    TICKS=$((TICKS + 1))
    sleep 30
  fi
done

echo ""
echo ">>> [wait_and_run_rq2] Previous job finished on ${HOST}! Launching run_large_rq2_queue.sh at $(kst)"
exec bash run_large_rq2_queue.sh "$@"
