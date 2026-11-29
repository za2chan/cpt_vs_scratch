#!/usr/bin/env bash
# Branch & evaluate MOMENT-1-Large CPT (A1_large, lr=3e-4, s0) for 2k, 4k, 8k, 16k
# from the already-saved WSD stable branch states (1800, 3600, 7200, 14400).
# Decay uses the fast trainer (train_large_wsd_fast.py, mb=1024, ~0.69 s/step), same as the 64k decay.
set -euo pipefail
cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k

PEAK_LR="3e-4"
SEED=0
RUN_DIR="runs/large_cpt_lr${PEAK_LR}_s${SEED}"
PREFIX="large_cpt_lr${PEAK_LR}_s${SEED}"

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

PY_NOMAX=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
PY_CU128=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
if "$PY_NOMAX" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  PY=$PY_NOMAX
else
  PY=$PY_CU128
fi

echo ">>> [large_cpt3e-4_early] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY} start=$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"

for B in 2000 4000 8000 16000; do
  CKPT=$(printf "%s/models/model_N%06d.pth" "${RUN_DIR}" "${B}")
  LABEL="${PREFIX}_N${B}"

  if [[ ! -f "${CKPT}" ]]; then
    echo ""
    echo "=================================================================="
    echo ">>> [DECAY] ${LABEL} (budget=${B}) @ $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
    echo "=================================================================="
    "$PY" train_large_wsd_fast.py \
      --run-dir "${RUN_DIR}" \
      --seed "${SEED}" \
      --peak-lr "${PEAK_LR}" \
      --micro-batch-size 1024 \
      --allow-code-change \
      --no-prewarm \
      decay --budget "${B}"
  else
    echo ">>> [SKIP DECAY] ${CKPT} already exists"
  fi

  echo ""
  echo "=================================================================="
  echo ">>> [EVAL 7-TASK] ${LABEL} @ $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
  echo "=================================================================="
  "$PY" eval_large_ckpt_fast.py \
    --label "${LABEL}" \
    --checkpoint "${CKPT}" \
    --local-cache "/tmp/jaechan_large_cpt3e-4_early_eval_cache" \
    --compare-labels "large_cpt_lr1e-5_s0_N${B}" "large_scratch_lr3e-4_s0_N${B}" "${LABEL}"
done

echo ""
echo ">>> [large_cpt3e-4_early] ALL 4 BUDGETS (2k, 4k, 8k, 16k) COMPLETE @ $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
