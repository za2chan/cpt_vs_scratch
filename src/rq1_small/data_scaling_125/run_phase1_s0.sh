#!/usr/bin/env bash
# Phase 1: 0.125 (1/8) Data Scaling — Seed 0, Both Arms (A1=CPT, A2=Scratch), All 6 Budgets (1k..32k)
#
# Protocol:
#   - Data: 1/8 of 12.06M windows (~1.51M, ~736 steps/ep), fixed permutation (SUBSET_SEED=20261121)
#   - Val:  full 750k windows (identical to 1.0 RQ1)
#   - LR:   1e-3 for both A1 and A2, warmup=500 fixed
#   - WSD:  stable to 28,800 keeping 900, 1800, 3600, 7200, 14400, 28800; decay to 1k..32k
#   - Eval: exact RQ1 7-task protocol (5 eval_tuned + turning_chatter eval_tuned_ext + McMaster Ridge)
#
# Usage:
#   # Sequential on 1 GPU (default EVAL_JOBS=1, or EVAL_JOBS=2/3 on H200 to speed up eval):
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125
#   EVAL_JOBS=2 nohup bash run_phase1_s0.sh > logs/phase1_s0_$(hostname -s).log 2>&1 < /dev/null &
#
#   # Optional: run only A1 or A2 (e.g. if splitting across 2 GPUs/servers):
#   GPU=0 EVAL_JOBS=2 nohup bash run_phase1_s0.sh A1 > logs/phase1_s0_A1_$(hostname -s).log 2>&1 < /dev/null &
#   GPU=1 EVAL_JOBS=2 nohup bash run_phase1_s0.sh A2 > logs/phase1_s0_A2_$(hostname -s).log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"

ARM_MODE=${1:-BOTH}
if [[ "$ARM_MODE" == "BOTH" ]]; then
  ARMS=(A1 A2)
elif [[ "$ARM_MODE" == "A1" || "$ARM_MODE" == "A2" ]]; then
  ARMS=("$ARM_MODE")
else
  echo "ERROR: arg must be BOTH, A1, or A2 (got $ARM_MODE)"; exit 2
fi

SEED=0
FRAC=0.125
WARMUP=500
LR=1e-3
UNTIL=28800
KEEP=(900 1800 3600 7200 14400 28800)
BUDGETS=(1000 2000 4000 8000 16000 32000)
EVAL_JOBS=${EVAL_JOBS:-1}

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

mkdir -p logs runs results

# Auto-select Python whose torch can initialize CUDA on this server's driver
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
else
  PY_NOMAX=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
  PY_CU128=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
  if "$PY_NOMAX" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    PY="$PY_NOMAX"
  else
    PY="$PY_CU128"
  fi
fi

stamp() { date -u +%FT%TZ; }
echo ">>> [Phase 1: 0.125 s0] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} arms=${ARMS[*]} eval_jobs=${EVAL_JOBS} py=${PY} $(stamp)"

# 1. Training (sequential on GPU)
PREWARM_DONE=0
for ARM in "${ARMS[@]}"; do
  TAG="f${FRAC}_${ARM}_s${SEED}"
  RUN_DIR="runs/${TAG}"
  echo ""
  echo "=================================================================="
  echo ">>> TRAIN ${TAG} (frac=${FRAC}, warmup=${WARMUP}, lr=${LR}) $(stamp)"
  echo "=================================================================="

  PREWARM_FLAG=()
  if [[ "$PREWARM_DONE" -eq 1 ]]; then
    PREWARM_FLAG=(--no-prewarm)
  fi

  "$PY" -u train_125.py \
    --run-dir "${RUN_DIR}" \
    --arm "${ARM}" \
    --seed "${SEED}" \
    --data-frac "${FRAC}" \
    --warmup "${WARMUP}" \
    --peak-lr "${LR}" \
    "${PREWARM_FLAG[@]}" \
    stable --until "${UNTIL}" --keep "${KEEP[@]}"
  PREWARM_DONE=1

  for B in "${BUDGETS[@]}"; do
    "$PY" -u train_125.py \
      --run-dir "${RUN_DIR}" \
      --arm "${ARM}" \
      --seed "${SEED}" \
      --data-frac "${FRAC}" \
      --warmup "${WARMUP}" \
      --peak-lr "${LR}" \
      --no-prewarm \
      decay --budget "${B}"
  done
  echo ">>> TRAIN DONE ${TAG} $(stamp)"
done

# 2. Evaluation (supports EVAL_JOBS=1..3 concurrent workers on H200)
echo ""
echo "=================================================================="
echo ">>> EVAL Phase 1 (arms=${ARMS[*]}, budgets=${BUDGETS[*]}, eval_jobs=${EVAL_JOBS}) $(stamp)"
echo "=================================================================="

if [[ "$EVAL_JOBS" -le 1 ]]; then
  for ARM in "${ARMS[@]}"; do
    TAG="f${FRAC}_${ARM}_s${SEED}"
    "$PY" -u eval_125.py \
      --run-dir "runs/${TAG}" \
      --label-prefix "${TAG}" \
      --budgets "${BUDGETS[@]}"
  done
else
  # Launch per-(arm, budget) jobs with up to EVAL_JOBS concurrent workers
  PIDS=()
  for ARM in "${ARMS[@]}"; do
    TAG="f${FRAC}_${ARM}_s${SEED}"
    for B in "${BUDGETS[@]}"; do
      while (( $(jobs -rp | wc -l) >= EVAL_JOBS )); do
        sleep 5
      done
      echo "  [eval launch] ${TAG}_N${B} $(stamp)"
      "$PY" -u eval_125.py \
        --run-dir "runs/${TAG}" \
        --label-prefix "${TAG}" \
        --budgets "${B}" \
        > "logs/eval_${TAG}_N${B}.log" 2>&1 &
      PIDS+=($!)
    done
  done
  FAIL=0
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
      FAIL=1
    fi
  done
  if [[ "$FAIL" -ne 0 ]]; then
    echo "ERROR: One or more parallel eval jobs failed! Check logs/eval_*.log"
    exit 1
  fi
fi

# 3. Summary & Overlay Plots (if both arms finished)
if [[ "$ARM_MODE" == "BOTH" ]]; then
  echo ""
  echo ">>> ANALYZE Phase 1 (seed 0) $(stamp)"
  "$PY" -u analyze_125_vs_100.py --seeds 0
fi

echo ">>> [Phase 1: 0.125 s0] ALL COMPLETE $(stamp)"
