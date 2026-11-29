#!/usr/bin/env bash
# MOMENT-1-Large CPT (lr=1e-5, WSD, 1 seed) — 2-Stage Pipeline:
#   Stage 1: stable 0 -> 28,800 (also saves 14,400 for optional 16k branch)
#            + decay 28,800 -> 32,000 + 7-task eval at 32k  (~22h on 1x H200)
#   Stage 2: stable 28,800 -> 57,600
#            + decay 57,600 -> 64,000 + 7-task eval at 64k  (~24h on 1x H200)
#
# Full resume safety: re-running skips completed stable states, decay models, and eval tasks.
# Set STOP_AFTER_32K=1 to stop automatically after 32k evaluation.
#
# Usage:
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k
#   mkdir -p logs
#   nohup bash run_large_cpt_64k.sh > logs/large_cpt_lr1e-5_s0_$(hostname | cut -d- -f1).log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"

SEED=${SEED:-0}
PEAK_LR=${PEAK_LR:-1e-5}
STOP_AFTER_32K=${STOP_AFTER_32K:-0}
RUN_DIR="runs/large_cpt_lr${PEAK_LR}_s${SEED}"
PREFIX="large_cpt_lr${PEAK_LR}_s${SEED}"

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

stamp() { date -u +%FT%TZ; }
echo ">>> [large_cpt_64k] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} seed=${SEED} lr=${PEAK_LR} py=${PY} $(stamp)"

# ── Stage 1: Train to 32k (WSD) & Evaluate ───────────────────────────────────
echo ""
echo ">>> [STAGE 1/2] Stable 0 -> 28,800 (keeping 1800 3600 7200 14400 28800) $(stamp)"
"$PY" train_large_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  stable --until 28800 --keep 1800 3600 7200 14400 28800

echo ">>> [STAGE 1/2] Decay 28,800 -> 32,000 $(stamp)"
"$PY" train_large_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --no-prewarm \
  decay --budget 32000

echo ">>> [STAGE 1/2] 7-Task Downstream Eval @ 32k $(stamp)"
"$PY" eval_large_ckpt.py \
  --label "${PREFIX}_N32000" \
  --checkpoint "${RUN_DIR}/models/model_N032000.pth" \
  --compare-labels "${PREFIX}_N32000"

if [[ "${STOP_AFTER_32K}" == "1" ]]; then
  echo ">>> STOP_AFTER_32K=1 set — pausing after 32k eval $(stamp)"
  exit 0
fi

# ── Stage 2: Continue Stable 28,800 -> 57,600, Decay to 64k & Evaluate ───────
echo ""
echo ">>> [STAGE 2/2] Stable 28,800 -> 57,600 (keeping 57,600) $(stamp)"
"$PY" train_large_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --no-prewarm \
  stable --until 57600 --keep 57600

echo ">>> [STAGE 2/2] Decay 57,600 -> 64,000 $(stamp)"
"$PY" train_large_wsd.py \
  --run-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --peak-lr "${PEAK_LR}" \
  --no-prewarm \
  decay --budget 64000

echo ">>> [STAGE 2/2] 7-Task Downstream Eval @ 64k $(stamp)"
"$PY" eval_large_ckpt.py \
  --label "${PREFIX}_N64000" \
  --checkpoint "${RUN_DIR}/models/model_N064000.pth" \
  --compare-labels "${PREFIX}_N32000" "${PREFIX}_N64000"

echo ">>> [large_cpt_64k] ALL STAGES (32k + 64k) COMPLETE $(stamp)"
