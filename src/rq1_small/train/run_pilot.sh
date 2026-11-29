#!/usr/bin/env bash
# LR pilot: one arm, one training seed, several peak LRs, budget 11,780 with the main WSD rule
# (stable to 10,602, then 1,178 cosine-decay steps). LR is chosen by full val loss of model_N011780.
#   bash run_pilot.sh A1 0 5e-6 1e-5 3e-5
#   bash run_pilot.sh A2 0 5e-5 1e-4 3e-4
set -euo pipefail
cd "$(dirname "$0")"
ARM=${1:?arm}; SEED=${2:?seed}; shift 2
[ $# -gt 0 ] || { echo 'give at least one peak LR' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/nomax_env/bin/python}
BUDGET=11780; BRANCH=10602
mkdir -p runs/pilot logs
for LR in "$@"; do
  RUN=runs/pilot/${ARM}_s${SEED}_lr${LR}
  COMMON=(--run-dir "$RUN" --arm "$ARM" --seed "$SEED" --peak-lr "$LR")
  echo ">>> $RUN  $(date -u +%FT%TZ)"
  "$PY" -u train.py "${COMMON[@]}" stable --until $BRANCH --keep $BRANCH
  "$PY" -u train.py "${COMMON[@]}" --no-prewarm decay --budget $BUDGET
done
echo "pilot done $(date -u +%FT%TZ)"
