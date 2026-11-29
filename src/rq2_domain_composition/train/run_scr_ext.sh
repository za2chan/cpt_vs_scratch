#!/usr/bin/env bash
# Scratch-only budget extension (seed 0): SCR to 2x / 4x the largest CPT budget (16k), following
# Reed et al. (HPT) where target-only scratch was trained to 2x/4x HPT's max budget.
#   bash train/run_scr_ext.sh R MB RMB
# Per corpus: resume the existing SCR stable run from step 14,400 to 57,600 (constant peak LR 1e-3),
# keeping full resume states at 28,800 and 57,600 (= 0.9N branch points), then budgets
# N = 32k, 64k (0.1N cosine decay to 0.1 x peak) -> models/model_N<N>.pth, then 04_eval_val.py.
# Same code (sha 0ee21d...), cache, LR, batch, schedule as run_combo.sh; CPT is NOT extended.
# Re-running resumes; finished models/evals are skipped. A failed job is logged and the next job runs.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TRAIN=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/train.py
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/cu128_env/bin/python}
SEED=0; LR=1e-3; INIT=SCR; ARM=A2
BUDGETS=(32000 64000)
KEEP=(28800 57600)
[ $# -gt 0 ] || { echo "usage: $0 R M B RM RB MB RMB"; exit 2; }
echo ">>> SCR extension  host $(hostname)  gpu ${CUDA_VISIBLE_DEVICES}  corpora: $*  $(date -u +%FT%TZ)"
for C in "$@"; do
  case $C in R|M|B|RM|RB|MB) CACHE=$HERE/cache/${C}_v2_seq512; RUN=$HERE/runs/main/${C}_${INIT}_s${SEED}_lr${LR};;
             RMB) CACHE=$HERE/cache/rmb_v2_seq512; RUN=$HERE/runs/pilot4k/${INIT}_s${SEED}_lr${LR};;
             *) echo "bad corpus $C"; exit 2;; esac
  [ -f "$RUN/states/step_014400.pt" ] || { echo "FAILED $C: $RUN/states/step_014400.pt missing"; continue; }
  COMMON=(--run-dir "$RUN" --arm $ARM --seed $SEED --peak-lr "$LR" --batch-size 2048 --cache "$CACHE")
  echo ">>> $C:SCR stable 14400 -> 57600  $RUN  $(date -u +%FT%TZ)"
  if ! "$PY" -u "$TRAIN" "${COMMON[@]}" stable --until 57600 --keep "${KEEP[@]}"; then
    echo "FAILED stable $C:SCR $RUN  $(date -u +%FT%TZ)"; continue
  fi
  for N in "${BUDGETS[@]}"; do
    M=$(printf 'model_N%06d' $N)
    echo ">>> $C:SCR decay N=$N  $(date -u +%FT%TZ)"
    "$PY" -u "$TRAIN" "${COMMON[@]}" --no-prewarm decay --budget $N || { echo "FAILED decay $C:SCR N=$N"; continue; }
    if [ ! -f "$RUN/logs/val_rmb_${M}.json" ]; then
      "$PY" -u "$HERE/scripts/04_eval_val.py" "$RUN" "${M}.pth" || echo "FAILED eval $C:SCR N=$N"
    fi
  done
  echo ">>> $C:SCR done  $(date -u +%FT%TZ)"
done
echo "run_scr_ext done $(hostname) $(date -u +%FT%TZ)"
