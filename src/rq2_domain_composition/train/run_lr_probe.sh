#!/usr/bin/env bash
# 2026-11-17 LR probe for the early-budget downstream dip (R+M+B corpus, seed 0, same cache / code / schedule as the pilot).
#  (a) 3e-4 pilot runs (CPT, SCR): add budgets N=1k/2k by decaying from their existing 900/1,800 states (no new stable steps).
#  (b) CPT 1e-4: new run runs/lr_probe/CPT_s0_lr1e-4, stable to 3,600 (keep 900/1,800/3,600), budgets N=1k/2k/4k.
#  Each new model gets the per-field RMB val (scripts/04_eval_val.py). Re-running skips finished models/evals.
#   nohup bash train/run_lr_probe.sh > logs/lr_probe_$(hostname | cut -d- -f1).log 2>&1 < /dev/null &
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TRAIN=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/train.py
CACHE=$HERE/cache/rmb_v2_seq512
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/cu128_env/bin/python}
SEED=0
echo ">>> lr_probe host $(hostname) $(date -u +%FT%TZ)"

budgets() {  # run_dir arm lr N...
  local RUN=$1 ARM=$2 LR=$3; shift 3
  local COMMON=(--run-dir "$RUN" --arm $ARM --seed $SEED --peak-lr "$LR" --batch-size 2048 --cache "$CACHE")
  for N in "$@"; do
    local M; M=$(printf 'model_N%06d' $N)
    if [ ! -f "$RUN/models/$M.pth" ]; then
      echo ">>> $RUN decay N=$N $(date -u +%FT%TZ)"
      "$PY" -u "$TRAIN" "${COMMON[@]}" --no-prewarm decay --budget $N || { echo "FAILED decay $RUN N=$N"; continue; }
    fi
    [ -f "$RUN/logs/val_rmb_$M.json" ] || "$PY" -u "$HERE/scripts/04_eval_val.py" "$RUN" "$M.pth" || echo "FAILED eval $RUN N=$N"
  done
}

# (a) 3e-4 pilot runs: 1k/2k from existing states
for INIT in CPT SCR; do
  case $INIT in CPT) ARM=A1;; SCR) ARM=A2;; esac
  budgets "$HERE/runs/pilot4k/${INIT}_s${SEED}_lr3e-4" $ARM 3e-4 1000 2000
done

# (b) CPT 1e-4 new run
RUN=$HERE/runs/lr_probe/CPT_s${SEED}_lr1e-4
echo ">>> $RUN stable 0->3600 $(date -u +%FT%TZ)"
if "$PY" -u "$TRAIN" --run-dir "$RUN" --arm A1 --seed $SEED --peak-lr 1e-4 --batch-size 2048 --cache "$CACHE" \
     stable --until 3600 --keep 900 1800 3600; then
  budgets "$RUN" A1 1e-4 1000 2000 4000
else
  echo "FAILED stable $RUN"
fi
echo "lr_probe done $(date -u +%FT%TZ)"
