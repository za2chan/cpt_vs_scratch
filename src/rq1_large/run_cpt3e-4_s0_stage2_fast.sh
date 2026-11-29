#!/usr/bin/env bash
# Fast resume of MOMENT-1-Large CPT (lr=3e-4, seed=0) Stage 2 (32k -> 64k) on H200 (~0.67s/step, 3.38x faster).
# IMPORTANT: Stop the old server02 process BEFORE launching this so two jobs never write to RUN_DIR!
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

kst() { TZ=Asia/Seoul date '+%F %T KST'; }

PEAK_LR=3e-4
SEED=0
RUN_DIR="runs/large_cpt_lr${PEAK_LR}_s${SEED}"
PREFIX="large_cpt_lr${PEAK_LR}_s${SEED}"
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

echo ">>> [large_cpt_s0_stage2_fast] START host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY} at $(kst)"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

echo ">>> [STAGE 2/2 FAST] Stable -> 57,600 (keeping 57,600) at $(kst)"
"$PY" train_large_wsd_fast.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --micro-batch-size 1024 \
  --allow-code-change \
  stable --until 57600 --keep 57600

echo ">>> [STAGE 2/2 FAST] Decay 57,600 -> 64,000 at $(kst)"
"$PY" train_large_wsd_fast.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --micro-batch-size 1024 \
  --allow-code-change \
  --no-prewarm \
  decay --budget 64000

echo ">>> [STAGE 2/2 FAST] 7-Task Downstream Eval @ 64k at $(kst)"
"$PY" eval_large_ckpt_fast.py \
  --label "${PREFIX}_N64000" \
  --checkpoint "${RUN_DIR}/models/model_N064000.pth" \
  --compare-labels \
    "large_cpt_lr1e-5_s0_N64000" \
    "large_scratch_lr3e-4_s0_N64000" \
    "large_scratch_lr3e-4_s1_N64000" \
    "large_scratch_lr3e-4_s2_N64000" \
    "${PREFIX}_N32000" \
    "${PREFIX}_N64000"

echo ">>> [large_cpt_s0_stage2_fast] ALL STAGES (32k + 64k) COMPLETE at $(kst)"
"$PY" plot_large_cpt_lr_vs_scratch.py 2>&1 | tail -9
