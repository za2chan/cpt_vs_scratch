#!/usr/bin/env bash
# Wait until a specific RQ2 lock directory is released (e.g. when migrating a job
# from another server to this server), then immediately launch run_large_rq2_queue.sh.
# Does not call ps/pgrep (safe on server03).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

LOCK_PATH="${WAIT_LOCK:?WAIT_LOCK must be set}"
kst() { TZ=Asia/Seoul date '+%F %T KST'; }
HOST=$(hostname -s)

echo ">>> [wait_lock_and_run_rq2] START on host=${HOST} (pid=$$) at $(kst)"
echo ">>> Waiting for lock release: ${LOCK_PATH}"
echo ">>> Queue settings: MB_MODE=${MB_MODE:-2M} MAX_BUDGET=${MAX_BUDGET:-32000} GPU=${GPU:-0} args=($*)"

TICKS=0
while [[ -d "${LOCK_PATH}" ]]; do
  if (( TICKS % 60 == 0 )); then
    OWNER=$(cat "${LOCK_PATH}/owner" 2>/dev/null || echo "unknown")
    echo ">>> [$(kst)] Still waiting for lock release... owner=[${OWNER}]"
  fi
  TICKS=$((TICKS + 1))
  sleep 5
done

echo ">>> [$(kst)] Lock released! Waiting 5s safety margin before claiming..."
sleep 5
echo ">>> [wait_lock_and_run_rq2] Launching run_large_rq2_queue.sh on ${HOST} at $(kst)"
exec bash run_large_rq2_queue.sh "$@"
