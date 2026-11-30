#!/usr/bin/env bash
# Server 2: MOMENT-1-Large Scratch (lr=3e-4) Seeds 1 & 2 — 2k, 4k, 8k, 16k Fast Decay + 7-Task Fast Eval
#
# Purpose:
#   Complete 3-seed (s0, s1, s2) coverage across 2k..64k for MOMENT-1-Large Scratch so Large Z-scores
#   can be computed from Large's own pretraining seed variance instead of borrowing Small's SD_seed.
#   (s0 already complete for 2k..128k; s1 & s2 already have stable branch states 1800, 3600, 7200, 14400
#    and complete 32k/64k checkpoints + evals.)
#
# Usage (on server02, after stopping large_rq2):
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k
#   nohup bash run_server2_large_scratch_s12_2k_16k.sh > logs/server2_large_scratch_s12_2k_16k_$(hostname -s).log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

kst() { TZ=Asia/Seoul date '+%F %T KST'; }

PEAK_LR="3e-4"
SEEDS=(1 2)
BUDGETS=(2000 4000 8000 16000)

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
else
  PY_CU128=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
  PY_NOMAX=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
  if "$PY_CU128" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    PY="$PY_CU128"
  else
    PY="$PY_NOMAX"
  fi
fi

echo "=================================================================="
echo ">>> [Server 2: Large Scratch s1 & s2 (2k, 4k, 8k, 16k)] START at $(kst)"
echo ">>> host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

PREWARM_DONE=0
for SEED in "${SEEDS[@]}"; do
  RUN_DIR="runs/large_scratch_lr${PEAK_LR}_s${SEED}"
  PREFIX="large_scratch_lr${PEAK_LR}_s${SEED}"

  for B in "${BUDGETS[@]}"; do
    CKPT=$(printf "%s/models/model_N%06d.pth" "${RUN_DIR}" "${B}")
    LABEL="${PREFIX}_N${B}"

    if [[ ! -f "${CKPT}" ]]; then
      PREWARM_FLAG=()
      if [[ "${PREWARM_DONE}" -eq 1 ]]; then
        PREWARM_FLAG=(--no-prewarm)
      fi
      echo ""
      echo "=================================================================="
      echo ">>> [DECAY FAST] ${LABEL} (seed=${SEED}, budget=${B}) at $(kst)"
      echo "=================================================================="
      "$PY" -u train_large_scratch_wsd_fast.py \
        --run-dir "${RUN_DIR}" \
        --seed "${SEED}" \
        --peak-lr "${PEAK_LR}" \
        --micro-batch-size 1024 \
        --allow-code-change \
        "${PREWARM_FLAG[@]}" \
        decay --budget "${B}"
      PREWARM_DONE=1
    else
      echo ">>> [SKIP DECAY] ${CKPT} already exists at $(kst)"
    fi

    echo ""
    echo "=================================================================="
    echo ">>> [EVAL 7-TASK FAST] ${LABEL} at $(kst)"
    echo "=================================================================="
    "$PY" -u eval_large_ckpt_fast.py \
      --label "${LABEL}" \
      --checkpoint "${CKPT}" \
      --tc-jobs 16 \
      --compare-labels \
        "large_scratch_lr${PEAK_LR}_s0_N${B}" \
        "${LABEL}"
  done
done

echo ""
echo ">>> [UNIFIED REFRESH] Running collect_unified_results.py at $(kst)"
"$PY" -u /mnt/workspace/jaechan_lee/cpt_vs_scratch/src/tools/collect_unified_results.py

echo ""
echo "=================================================================="
echo ">>> [Server 2: Large Scratch s1 & s2 (2k..16k)] ALL COMPLETE at $(kst)"
echo "=================================================================="
