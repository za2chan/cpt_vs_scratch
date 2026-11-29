#!/usr/bin/env bash
# MOMENT-1-Large 0.125 (1/8) Data-Scaling — Single-Arm Fast Runner (Train + 7-Task Fast Eval)
#
# Usage:
#   bash run_large_125_arm.sh A1   # CPT  (lr=3e-4, seed=0, 1k..32k)
#   bash run_large_125_arm.sh A2   # Scratch (lr=3e-4, seed=0, 1k..32k)
#
# Protocol:
#   - Data: 1/8 of 12.06M windows (1,507,916 windows, ~736 steps/ep), exact SUBSET_SEED=20261121
#           (subset_hash=f17131e3cf9adc66, identical to Small data_scaling_125)
#   - Val:  full 750,923 windows (identical to 1.0 RQ1 & Small 0.125)
#   - Opt:  peak_lr=3e-4, warmup=500, B=2048 (mb=1024 x 2 exact grad accum), FastT5 + torch.compile
#   - WSD:  stable -> 28,800 keeping 900 1800 3600 7200 14400 28800; decay & 7-task eval for 1k..32k
#   - Eval: eval_large_ckpt_fast.py (5 Table 7 tasks + Q2 Turning Chatter + McMaster LOCO Ridge)
set -euo pipefail
cd "$(dirname "$0")"

ARM=${1:-}
if [[ "$ARM" != "A1" && "$ARM" != "A2" ]]; then
  echo "Usage: $0 <A1|A2>   (A1=CPT, A2=Scratch)"
  exit 2
fi

ARM_NAME=$([[ "$ARM" == "A1" ]] && echo "cpt" || echo "scratch")
SEED=${SEED:-0}
FRAC=${FRAC:-0.125}
PEAK_LR=${PEAK_LR:-3e-4}
WARMUP=${WARMUP:-500}
MB=${MB:-1024}
UNTIL=28800
KEEP=(900 1800 3600 7200 14400 28800)
BUDGETS=(1000 2000 4000 8000 16000 32000)

TAG="large_f${FRAC}_${ARM_NAME}_lr${PEAK_LR}_s${SEED}"
RUN_DIR="runs/${TAG}"
RES_ROOT="$(pwd)/results"
EVAL_SCRIPT="/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/eval_large_ckpt_fast.py"
LOCAL_CACHE="/tmp/jaechan_large_ds125_eval_${TAG}_$$"

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

mkdir -p logs runs results

# Auto-select Python whose torch can initialize CUDA on this server (prefer cu128_env for FastT5/compile parity)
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

kst() { TZ=Asia/Seoul date '+%F %T KST'; }

echo "=================================================================="
echo ">>> [Large 0.125 ${ARM}/${ARM_NAME}] START at $(kst)"
echo ">>> host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY}"
echo ">>> tag=${TAG} frac=${FRAC} lr=${PEAK_LR} warmup=${WARMUP} mb=${MB}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv

# 1. Stable phase (0 -> 28,800)
echo ""
echo ">>> [1/2 STABLE] ${TAG} -> ${UNTIL} (keep: ${KEEP[*]}) at $(kst)"
"$PY" -u train_large_125_fast.py \
  --run-dir "${RUN_DIR}" \
  --arm "${ARM}" \
  --seed "${SEED}" \
  --data-frac "${FRAC}" \
  --peak-lr "${PEAK_LR}" \
  --warmup "${WARMUP}" \
  --micro-batch-size "${MB}" \
  stable --until "${UNTIL}" --keep "${KEEP[@]}"

echo ">>> [1/2 STABLE] DONE at $(kst)"

# 2. Decay + Fast 7-Task Eval per budget (incremental results)
COMPARE_SO_FAR=()
for B in "${BUDGETS[@]}"; do
  LABEL="${TAG}_N${B}"
  CKPT=$(printf "%s/models/model_N%06d.pth" "${RUN_DIR}" "${B}")
  COMPARE_SO_FAR+=("${LABEL}")

  echo ""
  echo "=================================================================="
  echo ">>> [2/2 DECAY] ${LABEL} (budget=${B}) at $(kst)"
  echo "=================================================================="
  "$PY" -u train_large_125_fast.py \
    --run-dir "${RUN_DIR}" \
    --arm "${ARM}" \
    --seed "${SEED}" \
    --data-frac "${FRAC}" \
    --peak-lr "${PEAK_LR}" \
    --warmup "${WARMUP}" \
    --micro-batch-size "${MB}" \
    --no-prewarm \
    decay --budget "${B}"

  echo ""
  echo "=================================================================="
  echo ">>> [2/2 EVAL 7-TASK FAST] ${LABEL} at $(kst)"
  echo "=================================================================="
  "$PY" -u "${EVAL_SCRIPT}" \
    --label "${LABEL}" \
    --checkpoint "${CKPT}" \
    --res-root "${RES_ROOT}" \
    --local-cache "${LOCAL_CACHE}" \
    --compare-labels "${COMPARE_SO_FAR[@]}"
done

rm -rf "${LOCAL_CACHE}"
echo ""
echo "=================================================================="
echo ">>> [Large 0.125 ${ARM}/${ARM_NAME}] ALL COMPLETE (1k..32k) at $(kst)"
echo "=================================================================="
