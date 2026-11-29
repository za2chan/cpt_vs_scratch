#!/usr/bin/env bash
# Seed-0 main runs: one model per GPU, jobs run in the order given.
#   bash train/run_combo.sh R:CPT R:SCR MB:CPT MB:SCR RMB:CPT
# Job = <corpus>:<init>, corpus in R M B RM RB MB RMB, init CPT (A1, public MOMENT-1-small) or
# SCR (A2, same config random init). Peak LR = ${LR:-1e-3} (4k pilot choice).
# Per job: stable (warmup 500, constant peak) to 14,400 keeping full resume states at
# 900/1,800/3,600/7,200/14,400, then budgets N = 1k,2k,4k,8k,16k (each 0.1N cosine decay from the
# 0.9N state to 0.1 x peak) -> models/model_N<N>.pth, then per-field val loss (04_eval_val.py).
# RMB continues the 4k pilot run in place (runs/pilot4k/<INIT>_s0_lr1e-3; resumes from step 3,600,
# its 4k model is reused); runs/main/RMB_<INIT>_s0_lr1e-3 is a symlink to it.
# Re-running resumes; finished budget models and evals are skipped. A failed job is logged and the next job runs.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TRAIN=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/train.py
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/cu128_env/bin/python}   # same torch as the pilot (run identity records it)
SEED=0; LR=${LR:-1e-3}
BUDGETS=(1000 2000 4000 8000 16000)
KEEP=(900 1800 3600 7200 14400)
[ $# -gt 0 ] || { echo "usage: $0 R:CPT R:SCR ..."; exit 2; }
echo ">>> host $(hostname)  gpu ${CUDA_VISIBLE_DEVICES}  jobs: $*  $(date -u +%FT%TZ)"
mkdir -p "$HERE/runs/main"
for JOB in "$@"; do
  C=${JOB%%:*}; INIT=${JOB#*:}
  case $INIT in CPT) ARM=A1;; SCR) ARM=A2;; *) echo "bad job $JOB"; exit 2;; esac
  case $C in R|M|B|RM|RB|MB|RMB) ;; *) echo "bad corpus $JOB"; exit 2;; esac
  if [ "$C" = RMB ]; then
    CACHE=$HERE/cache/rmb_v2_seq512
    RUN=$HERE/runs/pilot4k/${INIT}_s${SEED}_lr${LR}
    [ -f "$RUN/states/step_003600.pt" ] || { echo "FAILED $JOB: pilot state $RUN/states/step_003600.pt missing"; continue; }
    ln -sfn "../pilot4k/${INIT}_s${SEED}_lr${LR}" "$HERE/runs/main/RMB_${INIT}_s${SEED}_lr${LR}"
  else
    CACHE=$HERE/cache/${C}_v2_seq512
    RUN=$HERE/runs/main/${C}_${INIT}_s${SEED}_lr${LR}
  fi
  COMMON=(--run-dir "$RUN" --arm $ARM --seed $SEED --peak-lr "$LR" --batch-size 2048 --cache "$CACHE")
  echo ">>> $JOB stable -> 14400  $RUN  $(date -u +%FT%TZ)"
  if ! "$PY" -u "$TRAIN" "${COMMON[@]}" stable --until 14400 --keep "${KEEP[@]}"; then
    echo "FAILED stable $JOB $RUN  $(date -u +%FT%TZ)"; continue
  fi
  for N in "${BUDGETS[@]}"; do
    M=$(printf 'model_N%06d' $N)
    echo ">>> $JOB decay N=$N  $(date -u +%FT%TZ)"
    "$PY" -u "$TRAIN" "${COMMON[@]}" --no-prewarm decay --budget $N || { echo "FAILED decay $JOB N=$N"; continue; }
    if [ ! -f "$RUN/logs/val_rmb_${M}.json" ]; then
      "$PY" -u "$HERE/scripts/04_eval_val.py" "$RUN" "${M}.pth" || echo "FAILED eval $JOB N=$N"
    fi
  done
  echo ">>> $JOB done  $(date -u +%FT%TZ)"
done
echo "run_combo done $(hostname) $(date -u +%FT%TZ)"
