#!/usr/bin/env bash
# Extend MOMENT-1-Large Scratch (lr=3e-4, seed=0) from 64k -> 128k (WSD):
#   1) Stable 57,600 -> 115,200 (resumes automatically from states/step_057600.pt)
#   2) Decay  115,200 -> 128,000 -> models/model_N128000.pth
#   3) 7-Task Downstream Eval @ 128k
# Optional: WAIT_PID=<pid> waits for that PID to exit before starting.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

HOST_SHORT=$(hostname | cut -d- -f1)
kst() { TZ=Asia/Seoul date '+%F %T KST'; }

if [[ -n "${WAIT_PID:-}" ]]; then
  echo ">>> [large_scratch_s0_128k] Waiting for PID=${WAIT_PID} (Scratch s1 64k) to finish... $(kst)"
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 30
  done
  echo ">>> [large_scratch_s0_128k] PID=${WAIT_PID} finished at $(kst). Waiting 10s for GPU cleanup..."
  sleep 10
fi

PEAK_LR=3e-4
SEED=0
RUN_DIR="runs/large_scratch_lr${PEAK_LR}_s${SEED}"
PREFIX="large_scratch_lr${PEAK_LR}_s${SEED}"

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

# Same env as original s0 run (required for torch identity check in restore_state)
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python

echo ">>> [large_scratch_s0_128k] START host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY} at $(kst)"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

echo ">>> [128k] Stable 57,600 -> 115,200 (keep 86400 & 115200) at $(kst)"
"$PY" train_large_scratch_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  stable --until 115200 --keep 86400 115200

echo ">>> [128k] Decay 115,200 -> 128,000 at $(kst)"
"$PY" train_large_scratch_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --no-prewarm \
  decay --budget 128000

echo ">>> [128k] 7-Task Downstream Eval @ 128k at $(kst)"
"$PY" eval_large_ckpt.py \
  --label "${PREFIX}_N128000" \
  --checkpoint "${RUN_DIR}/models/model_N128000.pth" \
  --compare-labels \
    "large_cpt_lr1e-5_s0_N32000" \
    "large_cpt_lr1e-5_s0_N64000" \
    "${PREFIX}_N32000" \
    "${PREFIX}_N64000" \
    "${PREFIX}_N128000"

echo ">>> [large_scratch_s0_128k] ALL DONE at $(kst)"
