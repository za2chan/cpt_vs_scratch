#!/usr/bin/env bash
# CPT budget extension (seed 0 by default): mirror of run_scr_ext.sh to close the CPT-16k vs SCR-64k asymmetry.
#   bash train/run_cpt_ext.sh RMB R M RM
#   bash train/run_cpt_ext.sh B RB MB
# Per corpus: resume the existing CPT stable run from step 14,400 to 57,600 (constant peak LR 1e-3),
# keeping full resume states at 28,800 and 57,600 (= 0.9N branch points), then budgets
# N = 32k, 64k (0.1N cosine decay to 0.1 x peak) -> models/model_N<N>.pth, then 04_eval_val.py.
# Note: --allow-code-change is passed because cpt_vs_scratch/train/train.py was updated on 2026-11-18
# (added --allow-torch-change) without altering training math or RNG.
# Re-running resumes; finished models/evals are skipped. A failed job is logged and the next job runs.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TRAIN=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/train.py
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONHASHSEED=0

PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/cu128_env/bin/python}
SEED=${SEED:-0}
LR=${LR:-1e-3}
INIT=CPT
ARM=A1
BUDGETS=(32000 64000)
KEEP=(28800 57600)

[ $# -gt 0 ] || { echo "usage: $0 R M B RM RB MB RMB"; exit 2; }
LOCKROOT="$HERE/runs/.locks"
mkdir -p "$LOCKROOT"

echo ">>> CPT extension  host $(hostname)  gpu ${CUDA_VISIBLE_DEVICES}  seed=${SEED}  lr=${LR}  py=${PY}  corpora: $*  $(date -u +%FT%TZ)"
for C in "$@"; do
  case $C in
    R|M|B|RM|RB|MB)
      CACHE=$HERE/cache/${C}_v2_seq512
      RUN=$HERE/runs/main/${C}_${INIT}_s${SEED}_lr${LR}
      ;;
    RMB)
      CACHE=$HERE/cache/rmb_v2_seq512
      if [ "$SEED" = "0" ]; then
        RUN=$HERE/runs/pilot4k/${INIT}_s${SEED}_lr${LR}
      else
        RUN=$HERE/runs/main/RMB_${INIT}_s${SEED}_lr${LR}
      fi
      ;;
    *) echo "bad corpus $C"; exit 2 ;;
  esac

  [ -f "$RUN/states/step_014400.pt" ] || { echo "FAILED $C: $RUN/states/step_014400.pt missing"; continue; }

  LOCKDIR="$LOCKROOT/${C}_${INIT}_s${SEED}_lr${LR}.lock"
  if ! mkdir "$LOCKDIR" 2>/dev/null; then
    echo "SKIP LOCKED $C:${INIT}:s${SEED} ($(cat "$LOCKDIR/owner" 2>/dev/null || echo unknown))  $(date -u +%FT%TZ)"
    continue
  fi
  echo "$(hostname) pid=$$ $(date -u +%FT%TZ)" > "$LOCKDIR/owner"

  COMMON=(--run-dir "$RUN" --arm "$ARM" --seed "$SEED" --peak-lr "$LR" --batch-size 2048 --cache "$CACHE" --allow-code-change)
  echo ">>> $C:CPT:s${SEED} stable 14400 -> 57600  $RUN  $(date -u +%FT%TZ)"
  if ! "$PY" -u "$TRAIN" "${COMMON[@]}" stable --until 57600 --keep "${KEEP[@]}"; then
    echo "FAILED stable $C:CPT:s${SEED} $RUN  $(date -u +%FT%TZ)"
    rm -rf "$LOCKDIR"
    continue
  fi
  for N in "${BUDGETS[@]}"; do
    M=$(printf 'model_N%06d' "$N")
    echo ">>> $C:CPT:s${SEED} decay N=$N  $(date -u +%FT%TZ)"
    "$PY" -u "$TRAIN" "${COMMON[@]}" --no-prewarm decay --budget "$N" || { echo "FAILED decay $C:CPT:s${SEED} N=$N"; continue; }
    if [ ! -f "$RUN/logs/val_rmb_${M}.json" ]; then
      "$PY" -u "$HERE/scripts/04_eval_val.py" "$RUN" "${M}.pth" || echo "FAILED eval $C:CPT:s${SEED} N=$N"
    fi
  done
  rm -rf "$LOCKDIR"
  echo ">>> $C:CPT:s${SEED} done  $(date -u +%FT%TZ)"
done
echo "run_cpt_ext done $(hostname) $(date -u +%FT%TZ)"
