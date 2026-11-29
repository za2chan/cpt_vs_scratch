#!/usr/bin/env bash
# MOMENT-1-Large Scratch (A2_large, WSD, 1 seed) — 2-Stage Pipeline (32k eval -> 64k eval).
# Saves ALL 6 branch states (1800, 3600, 7200, 14400, 28800, 57600) so 2k/4k/8k/16k can be
# branched and evaluated later with zero re-training!
#
# Usage:
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k
#   nohup bash run_large_scratch_64k.sh <PEAK_LR> > logs/large_scratch_lr<PEAK_LR>_s0_$(hostname | cut -d- -f1).log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"

PEAK_LR=${1:?Usage: bash run_large_scratch_64k.sh <PEAK_LR e.g. 3e-4> [SEED=0]}
SEED=${2:-0}
STOP_AFTER_32K=${STOP_AFTER_32K:-0}
RUN_DIR="runs/large_scratch_lr${PEAK_LR}_s${SEED}"
PREFIX="large_scratch_lr${PEAK_LR}_s${SEED}"

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

mkdir -p logs runs results

PY_NOMAX=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
PY_CU128=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
if "$PY_NOMAX" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  PY=$PY_NOMAX
else
  PY=$PY_CU128
fi

echo ">>> [large_scratch_64k] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} seed=${SEED} lr=${PEAK_LR} py=${PY}"

# ── Stage 1: Stable 0 -> 28,800 (keeping ALL branch states: 2k, 4k, 8k, 16k, 32k) ──
echo ">>> [STAGE 1/2] Stable 0 -> 28,800 (keeping 1800 3600 7200 14400 28800)"
"$PY" train_large_scratch_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  stable --until 28800 --keep 1800 3600 7200 14400 28800

echo ">>> [STAGE 1/2] Decay 28,800 -> 32,000"
"$PY" train_large_scratch_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --no-prewarm \
  decay --budget 32000

echo ">>> [STAGE 1/2] 7-Task Downstream Eval @ 32k"
"$PY" eval_large_ckpt.py \
  --label "${PREFIX}_N32000" \
  --checkpoint "${RUN_DIR}/models/model_N032000.pth" \
  --compare-labels "large_cpt_lr1e-5_s0_N32000" "${PREFIX}_N32000"

if [[ "${STOP_AFTER_32K}" == "1" ]]; then
  echo ">>> STOP_AFTER_32K=1 set — pausing after 32k eval"
  exit 0
fi

# ── Stage 2: Stable 28,800 -> 57,600, Decay 64k & Evaluate ──────────────────
echo ">>> [STAGE 2/2] Stable 28,800 -> 57,600 (keeping 57600)"
"$PY" train_large_scratch_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --no-prewarm \
  stable --until 57600 --keep 57600

echo ">>> [STAGE 2/2] Decay 57,600 -> 64,000"
"$PY" train_large_scratch_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --no-prewarm \
  decay --budget 64000

echo ">>> [STAGE 2/2] 7-Task Downstream Eval @ 64k"
"$PY" eval_large_ckpt.py \
  --label "${PREFIX}_N64000" \
  --checkpoint "${RUN_DIR}/models/model_N064000.pth" \
  --compare-labels "large_cpt_lr1e-5_s0_N32000" "large_cpt_lr1e-5_s0_N64000" "${PREFIX}_N32000" "${PREFIX}_N64000"

echo ">>> [large_scratch_64k] ALL STAGES (32k + 64k) COMPLETE"
