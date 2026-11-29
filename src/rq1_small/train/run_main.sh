#!/usr/bin/env bash
# Main run for one arm and training seed: stable path to 57,600 keeping every branch state,
# then the budget models N = 2k..64k (each decays from 0.9N to N).
#   bash run_main.sh A1 0 <peak LR from the pilot>     -> runs/main/A1_s0_lr<peak LR>
# The run directory includes the LR, so the conservative-LR sensitivity run (A1, 1e-4) and the
# pilot-selected run (A1, 1e-3) of the same seed never share a directory.
# Re-running the same command resumes; finished decay models are skipped.
set -euo pipefail
cd "$(dirname "$0")"
ARM=${1:?arm}; SEED=${2:?seed}; LR=${3:?peak lr}
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/nomax_env/bin/python}
BUDGETS=(2000 4000 8000 16000 32000 64000)
BRANCHES=(1800 3600 7200 14400 28800 57600)
RUN=runs/main/${ARM}_s${SEED}_lr${LR}
COMMON=(--run-dir "$RUN" --arm "$ARM" --seed "$SEED" --peak-lr "$LR")
mkdir -p runs/main
echo ">>> $RUN stable  $(date -u +%FT%TZ)"
"$PY" -u train.py "${COMMON[@]}" stable --until 57600 --keep "${BRANCHES[@]}"
for N in "${BUDGETS[@]}"; do
  echo ">>> $RUN decay N=$N  $(date -u +%FT%TZ)"
  "$PY" -u train.py "${COMMON[@]}" --no-prewarm decay --budget "$N"
done
echo "main done $RUN $(date -u +%FT%TZ)"
