#!/usr/bin/env bash
# Phase 2: 0.125 (1/8) Data Scaling — Seeds 1 & 2, Both Arms (A1=CPT, A2=Scratch)
#
# - Trains and saves ALL 6 checkpoints (1k, 2k, 4k, 8k, 16k, 32k) for each seed & arm.
# - Evaluates ONLY the 4 budgets around the crossover passed via EVAL_BUDGETS (e.g. "2000 4000 8000 16000").
#   (Remaining 2 checkpoints stay saved under runs/*/models/ so they can be evaluated later if needed.)
#
# Usage:
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125
#   # Example: evaluate 2k, 4k, 8k, 16k for seeds 1 and 2 with 2 parallel eval workers:
#   EVAL_JOBS=2 nohup bash run_phase2_s12.sh "2000 4000 8000 16000" > logs/phase2_s12_$(hostname -s).log 2>&1 < /dev/null &
#
#   # Optional: run only seed 1 or seed 2 (e.g. across 2 servers/GPUs):
#   SEEDS="1" EVAL_JOBS=2 nohup bash run_phase2_s12.sh "2000 4000 8000 16000" > logs/phase2_s1_$(hostname -s).log 2>&1 < /dev/null &
#   SEEDS="2" EVAL_JOBS=2 nohup bash run_phase2_s12.sh "2000 4000 8000 16000" > logs/phase2_s2_$(hostname -s).log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"

EVAL_BUDGETS_STR=${1:?Usage: bash run_phase2_s12.sh "<4 eval budgets, e.g. '2000 4000 8000 16000'>"}
read -r -a EVAL_BUDGETS <<< "$EVAL_BUDGETS_STR"

SEEDS_STR=${SEEDS:-"1 2"}
read -r -a SEED_LIST <<< "$SEEDS_STR"
ARMS=(A1 A2)

FRAC=0.125
WARMUP=500
LR=1e-3
UNTIL=28800
KEEP=(900 1800 3600 7200 14400 28800)
ALL_BUDGETS=(1000 2000 4000 8000 16000 32000)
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
echo ">>> [Phase 2: 0.125 s1-2] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} seeds=${SEED_LIST[*]} eval_budgets=${EVAL_BUDGETS[*]} eval_jobs=${EVAL_JOBS} py=${PY} $(stamp)"

# 1. Train & save ALL 6 checkpoints for each seed & arm
PREWARM_DONE=0
for SEED in "${SEED_LIST[@]}"; do
  for ARM in "${ARMS[@]}"; do
    TAG="f${FRAC}_${ARM}_s${SEED}"
    RUN_DIR="runs/${TAG}"
    echo ""
    echo "=================================================================="
    echo ">>> TRAIN ${TAG} (save all 6 ckpts: ${ALL_BUDGETS[*]}) $(stamp)"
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

    for B in "${ALL_BUDGETS[@]}"; do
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
done

# 2. Evaluate ONLY the 4 crossover-region budgets
echo ""
echo "=================================================================="
echo ">>> EVAL Phase 2 (seeds=${SEED_LIST[*]}, eval_budgets=${EVAL_BUDGETS[*]}, eval_jobs=${EVAL_JOBS}) $(stamp)"
echo "=================================================================="

if [[ "$EVAL_JOBS" -le 1 ]]; then
  for SEED in "${SEED_LIST[@]}"; do
    for ARM in "${ARMS[@]}"; do
      TAG="f${FRAC}_${ARM}_s${SEED}"
      "$PY" -u eval_125.py \
        --run-dir "runs/${TAG}" \
        --label-prefix "${TAG}" \
        --budgets "${EVAL_BUDGETS[@]}"
    done
  done
else
  PIDS=()
  for SEED in "${SEED_LIST[@]}"; do
    for ARM in "${ARMS[@]}"; do
      TAG="f${FRAC}_${ARM}_s${SEED}"
      for B in "${EVAL_BUDGETS[@]}"; do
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

# 3. Full 3-seed analysis & overlay plots (if s0, s1, s2 all exist)
echo ""
echo ">>> ANALYZE 0.125 vs 1.0 $(stamp)"
"$PY" -u analyze_125_vs_100.py --seeds 0 "${SEED_LIST[@]}"

echo ">>> [Phase 2: 0.125 s1-2] ALL COMPLETE $(stamp)"
