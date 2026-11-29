#!/usr/bin/env bash
# MOMENT-1-Large CPT (lr=3e-4, seed=0) Stage 3: stable 57.6k -> 115.2k, decay -> 128k, fast eval. Fast trainer (mb 1024).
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

echo ">>> [large_cpt_s0_stage3_128k] START host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} at $(kst)"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

echo ">>> [STAGE 3 FAST] Stable 57,600 -> 115,200 (keeping 115,200) at $(kst)"
"$PY" train_large_wsd_fast.py --run-dir "${RUN_DIR}" --seed "${SEED}" --peak-lr "${PEAK_LR}" \
  --micro-batch-size 1024 --allow-code-change \
  stable --until 115200 --keep 115200

echo ">>> [STAGE 3 FAST] Decay 115,200 -> 128,000 at $(kst)"
"$PY" train_large_wsd_fast.py --run-dir "${RUN_DIR}" --seed "${SEED}" --peak-lr "${PEAK_LR}" \
  --micro-batch-size 1024 --allow-code-change --no-prewarm \
  decay --budget 128000

echo ">>> [STAGE 3 FAST] 7-Task Downstream Eval @ 128k at $(kst)"
"$PY" eval_large_ckpt_fast.py \
  --label "${PREFIX}_N128000" \
  --checkpoint "${RUN_DIR}/models/model_N128000.pth" \
  --compare-labels "large_cpt_lr1e-5_s0_N64000" "large_scratch_lr3e-4_s0_N64000" \
    "${PREFIX}_N32000" "${PREFIX}_N64000" "${PREFIX}_N128000"

echo ">>> [large_cpt_s0_stage3_128k] COMPLETE at $(kst)"
"$PY" plot_large_cpt_lr_vs_scratch.py 2>&1 | tail -10 || true
