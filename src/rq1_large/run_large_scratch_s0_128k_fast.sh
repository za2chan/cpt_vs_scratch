#!/usr/bin/env bash
# Fast resume of MOMENT-1-Large Scratch (lr=3e-4, seed=0) 128k on H200 (~0.67s/step, 3.38x faster).
# IMPORTANT: Stop the old server03 process BEFORE launching this so two jobs never write to RUN_DIR!
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

kst() { TZ=Asia/Seoul date '+%F %T KST'; }

PEAK_LR=3e-4
SEED=0
RUN_DIR="runs/large_scratch_lr${PEAK_LR}_s${SEED}"
PREFIX="large_scratch_lr${PEAK_LR}_s${SEED}"
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

echo ">>> [large_scratch_s0_128k_fast] START host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY} at $(kst)"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

echo ">>> [128k FAST] Stable -> 115,200 (keep 86400 & 115200) at $(kst)"
"$PY" train_large_scratch_wsd_fast.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --micro-batch-size 1024 \
  --allow-code-change \
  stable --until 115200 --keep 86400 115200

echo ">>> [128k FAST] Decay 115,200 -> 128,000 at $(kst)"
"$PY" train_large_scratch_wsd_fast.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --micro-batch-size 1024 \
  --allow-code-change \
  --no-prewarm \
  decay --budget 128000

echo ">>> [128k FAST] 7-Task Downstream Eval (FAST) @ 128k at $(kst)"
"$PY" eval_large_ckpt_fast.py \
  --label "${PREFIX}_N128000" \
  --checkpoint "${RUN_DIR}/models/model_N128000.pth" \
  --compare-labels \
    "large_cpt_lr1e-5_s0_N32000" \
    "large_cpt_lr1e-5_s0_N64000" \
    "${PREFIX}_N32000" \
    "${PREFIX}_N64000" \
    "${PREFIX}_N128000"

echo ">>> [large_scratch_s0_128k_fast] ALL DONE at $(kst)"
