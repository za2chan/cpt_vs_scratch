#!/usr/bin/env bash
# Wait for this server's conservative-LR run (A1, 1e-4) to finish cleanly, then run the main
# experiment for the same training seed: A1 at 1e-3, then A2 at 1e-3.
#   nohup bash queue_main.sh <seed> > logs/queue_s<seed>.log 2>&1 < /dev/null &
# If the 1e-4 log shows an error, nothing is started.
set -uo pipefail
cd "$(dirname "$0")"
SEED=${1:?seed}; MAIN_LR=${MAIN_LR:-1e-3}
WAIT_LOG=logs/main_A1_s${SEED}_lr1e-4.log
echo "queue s${SEED}: waiting for 'main done' in $WAIT_LOG  $(date -u +%FT%TZ)"
until grep -q "main done runs/main/A1_s${SEED}_lr1e-4" "$WAIT_LOG" 2>/dev/null; do
  if grep -qE "Traceback|Error:|Killed" "$WAIT_LOG" 2>/dev/null; then
    echo "queue s${SEED}: error in $WAIT_LOG; not starting the main runs  $(date -u +%FT%TZ)"; exit 1
  fi
  sleep 60
done
echo "queue s${SEED}: start A1 ${MAIN_LR}  $(date -u +%FT%TZ)"
bash run_main.sh A1 "$SEED" "$MAIN_LR" > logs/main_A1_s${SEED}_lr${MAIN_LR}.log 2>&1
echo "queue s${SEED}: A1 exit $?; start A2 ${MAIN_LR}  $(date -u +%FT%TZ)"
bash run_main.sh A2 "$SEED" "$MAIN_LR" > logs/main_A2_s${SEED}_lr${MAIN_LR}.log 2>&1
echo "queue s${SEED}: A2 exit $?  $(date -u +%FT%TZ)"
