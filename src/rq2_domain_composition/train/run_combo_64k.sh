#!/usr/bin/env bash
# Symmetric 0 -> 64k training for any (corpus, init, seed) in Q2 (manufacturing_adaptation_strategy).
#   bash train/run_combo_64k.sh RMB:CPT:1 RMB:SCR:1 R:CPT:1 R:SCR:1
#
# Job format: <corpus>:<init>:<seed>
#   corpus : R | M | B | RM | RB | MB | RMB
#   init   : CPT (A1, public MOMENT-1-small) | SCR (A2, same config random init)
#   seed   : non-negative integer (e.g. 0, 1, 2)
#
# Per job:
#   1. stable (warmup 500, constant peak LR=1e-3) to 57,600, keeping full resume states at
#      900 / 1,800 / 3,600 / 7,200 / 14,400 / 28,800 / 57,600 (= 0.9N branch points).
#   2. cosine decay (0.1N to 0.1 x peak) for N = 1k, 2k, 4k, 8k, 16k, 32k, 64k -> models/model_N<N>.pth
#   3. per-field val reconstruction loss via scripts/04_eval_val.py -> logs/val_rmb_model_N<N>.json
#
# Notes:
# - Uses cu128_env (torch 2.11.0+cu128), identical to all seed-0 Q2 runs.
# - For RMB + seed=0, reuses runs/pilot4k/<INIT>_s0_lr<LR> (with symlink in runs/main/).
#   For seed >= 1, writes directly to runs/main/<C>_<INIT>_s<SEED>_lr<LR>.
# - Uses atomic mkdir locks under runs/.locks/ so multiple servers on shared NFS cannot collide.
# - Resumable & idempotent: existing states, finished decay models, and finished val evals are skipped.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TRAIN=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/train.py
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONHASHSEED=0

PY=${PYTHON:-/mnt/workspace/jaechan_lee/project/cu128_env/bin/python}
LR=${LR:-1e-3}
if [ -n "${BUDGETS_STR:-}" ]; then
  read -r -a BUDGETS <<< "$BUDGETS_STR"
else
  BUDGETS=(1000 2000 4000 8000 16000 32000 64000)
fi
KEEP=(900 1800 3600 7200 14400 28800 57600)

[ $# -gt 0 ] || { echo "usage: $0 <corpus>:<CPT|SCR>:<seed> [...]"; exit 2; }
mkdir -p "$HERE/runs/main" "$HERE/runs/.locks"
LOCKROOT="$HERE/runs/.locks"

echo ">>> combo_64k  host $(hostname)  gpu ${CUDA_VISIBLE_DEVICES}  lr=${LR}  py=${PY}  jobs($#): $*  $(date -u +%FT%TZ)"

for JOB in "$@"; do
  IFS=':' read -r C INIT SEED EXTRA <<< "$JOB"
  if [ -n "${EXTRA:-}" ] || [ -z "${C:-}" ] || [ -z "${INIT:-}" ] || [ -z "${SEED:-}" ]; then
    echo "bad job spec '$JOB' (expected <corpus>:<CPT|SCR>:<seed>)"; exit 2
  fi
  case "$INIT" in
    CPT) ARM=A1 ;;
    SCR) ARM=A2 ;;
    *) echo "bad init '$INIT' in $JOB"; exit 2 ;;
  esac
  case "$C" in
    R|M|B|RM|RB|MB) CACHE=$HERE/cache/${C}_v2_seq512 ;;
    RMB)            CACHE=$HERE/cache/rmb_v2_seq512 ;;
    *) echo "bad corpus '$C' in $JOB"; exit 2 ;;
  esac
  case "$SEED" in
    ''|*[!0-9]*) echo "bad seed '$SEED' in $JOB"; exit 2 ;;
  esac

  if [ "$C" = "RMB" ] && [ "$SEED" = "0" ]; then
    RUN=$HERE/runs/pilot4k/${INIT}_s0_lr${LR}
    ln -sfn "../pilot4k/${INIT}_s0_lr${LR}" "$HERE/runs/main/RMB_${INIT}_s0_lr${LR}"
  else
    RUN=$HERE/runs/main/${C}_${INIT}_s${SEED}_lr${LR}
  fi

  LOCKDIR="$LOCKROOT/${C}_${INIT}_s${SEED}_lr${LR}.lock"
  if ! mkdir "$LOCKDIR" 2>/dev/null; then
    echo "SKIP LOCKED $JOB ($(cat "$LOCKDIR/owner" 2>/dev/null || echo unknown))  $(date -u +%FT%TZ)"
    continue
  fi
  echo "$(hostname) pid=$$ $(date -u +%FT%TZ)" > "$LOCKDIR/owner"

  COMMON=(--run-dir "$RUN" --arm "$ARM" --seed "$SEED" --peak-lr "$LR" --batch-size 2048 --cache "$CACHE")
  # Allow resuming pre-2026-11-18 runs (e.g. seed 0) whose recorded train.py sha256 predates --allow-torch-change
  if [ -f "$RUN/run.json" ]; then
    COMMON+=(--allow-code-change)
  fi

  echo ">>> $JOB stable -> 57600  $RUN  $(date -u +%FT%TZ)"
  if ! "$PY" -u "$TRAIN" "${COMMON[@]}" stable --until 57600 --keep "${KEEP[@]}"; then
    echo "FAILED stable $JOB $RUN  $(date -u +%FT%TZ)"
    rm -rf "$LOCKDIR"
    continue
  fi

  for N in "${BUDGETS[@]}"; do
    M=$(printf 'model_N%06d' "$N")
    echo ">>> $JOB decay N=$N  $(date -u +%FT%TZ)"
    "$PY" -u "$TRAIN" "${COMMON[@]}" --no-prewarm decay --budget "$N" || { echo "FAILED decay $JOB N=$N"; continue; }
    if [ ! -f "$RUN/logs/val_rmb_${M}.json" ]; then
      "$PY" -u "$HERE/scripts/04_eval_val.py" "$RUN" "${M}.pth" || echo "FAILED eval $JOB N=$N"
    fi
  done

  rm -rf "$LOCKDIR"
  echo ">>> $JOB done  $(date -u +%FT%TZ)"
done
echo "run_combo_64k done $(hostname) $(date -u +%FT%TZ)"
