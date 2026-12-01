#!/usr/bin/env bash
# Wait for a specific PID on THIS server to finish (without calling ps/pgrep,
# avoiding /proc do_task_stat hangs on nodes with D-state processes), then
# immediately start pulling jobs from run_large_rq2_queue.sh.
#
# Usage:
#   WAIT_PID=929254 MB_MODE=2M MAX_BUDGET=32000 nohup bash wait_pid_and_run_rq2.sh > logs/wait_rq2_$(hostname -s).log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

if [[ -z "${WAIT_PID:-}" ]]; then
  echo "ERROR: WAIT_PID must be set"
  exit 2
fi

kst() { TZ=Asia/Seoul date '+%F %T KST'; }
HOST=$(hostname -s)

echo ">>> [wait_pid_and_run_rq2] START on host=${HOST} (pid=$$) at $(kst)"
echo ">>> Watching WAIT_PID=${WAIT_PID} via kill -0 (bypassing ps/pgrep D-state hang)"
echo ">>> Queue settings: MB_MODE=${MB_MODE:-2M} MAX_BUDGET=${MAX_BUDGET:-32000} GPU=${GPU:-0} args=($*)"

IDLE_STREAK=0
TICKS=0
while true; do
  if kill -0 "${WAIT_PID}" 2>/dev/null; then
    IDLE_STREAK=0
    if (( TICKS % 20 == 0 )); then
      GPU_STAT=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo "n/a")
      CMD=$(tr '\0' ' ' < "/proc/${WAIT_PID}/cmdline" 2>/dev/null | cut -c1-120 || echo "pid=${WAIT_PID}")
      echo ">>> [$(kst)] Still waiting... gpu=[${GPU_STAT}] active=[${WAIT_PID} ${CMD}]"
    fi
    TICKS=$((TICKS + 1))
    sleep 30
  else
    IDLE_STREAK=$((IDLE_STREAK + 1))
    echo ">>> [$(kst)] WAIT_PID=${WAIT_PID} exited (idle check ${IDLE_STREAK}/2)"
    if [[ "${IDLE_STREAK}" -ge 2 ]]; then
      break
    fi
    sleep 30
  fi
done

echo ""
echo ">>> [wait_pid_and_run_rq2] Previous job (pid=${WAIT_PID}) finished on ${HOST}! Launching run_large_rq2_queue.sh at $(kst)"
exec bash run_large_rq2_queue.sh "$@"
