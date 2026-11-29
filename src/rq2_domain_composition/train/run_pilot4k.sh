#!/usr/bin/env bash
# 4k LR pilot on the R+M+B v2 cache with the unchanged cpt_vs_scratch training entry point.
# Per run: stable (warmup 500, constant peak) to 3,600 keeping full resume states at 900/1,800/3,600,
# then decay N=4,000 (400 cosine steps from the 3,600 state to 0.1 x peak) -> models/model_N004000.pth,
# then per-field / per-dataset val loss (scripts/04_eval_val.py).
#   bash train/run_pilot4k.sh CPT:3e-4 CPT:1e-3 SCR:3e-4 SCR:1e-3
# CPT = arm A1 (public MOMENT-1-small), SCR = arm A2 (same config, random init). Seed 0.
# A failed run (e.g. non-finite loss) is recorded in logs and the next run continues.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TRAIN=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/train.py
CACHE=$HERE/cache/rmb_v2_seq512
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/cu128_env/bin/python}   # server02 driver is CUDA 12.8; nomax_env torch (cu130) cannot init CUDA
SEED=0
[ $# -gt 0 ] || set -- CPT:3e-4 CPT:1e-3 SCR:3e-4 SCR:1e-3
for JOB in "$@"; do
  INIT=${JOB%%:*}; LR=${JOB#*:}
  case $INIT in CPT) ARM=A1;; SCR) ARM=A2;; *) echo "bad job $JOB"; exit 2;; esac
  RUN=$HERE/runs/pilot4k/${INIT}_s${SEED}_lr${LR}
  COMMON=(--run-dir "$RUN" --arm $ARM --seed $SEED --peak-lr "$LR" --batch-size 2048 --cache "$CACHE")
  echo ">>> $RUN stable 0->3600  $(date -u +%FT%TZ)"
  if "$PY" -u "$TRAIN" "${COMMON[@]}" stable --until 3600 --keep 900 1800 3600; then
    echo ">>> $RUN decay N=4000  $(date -u +%FT%TZ)"
    "$PY" -u "$TRAIN" "${COMMON[@]}" --no-prewarm decay --budget 4000 || echo "FAILED decay $RUN"
  else
    echo "FAILED stable $RUN"
  fi
  [ -f "$RUN/models/model_N004000.pth" ] && "$PY" -u "$HERE/scripts/04_eval_val.py" "$RUN" || true
done
echo "pilot4k done $(date -u +%FT%TZ)"
