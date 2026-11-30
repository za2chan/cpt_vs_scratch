#!/usr/bin/env bash
# Shared Per-Arm Pipeline for RQ2 Data-Scaling & Fixed-Mask Probe (MOMENT-1-small, seed=0, lr=1e-3, bs=2048)
#
# Usage: bash run_arm_pipeline.sh A1   (Server 1: CPT)
#        bash run_arm_pipeline.sh A2   (Server 3: Scratch)
#
# Phases for the specified arm (A1 or A2):
#   0. Verify fixed-mask determinism (logs/verify_fixed_mask_<ARM>.json)
#   1. 1/8 Fixed-Mask: stable -> 28,800 (keep 900, 1800, 3600, 7200, 14400, 28800),
#      decay 1k, 2k, 4k, 8k, 16k, 32k (full val) + parallel canonical 7-task eval on ALL 6 ckpts
#   2. Full (1.0) Fixed-Mask: stable -> 28,800 (keep 1800, 3600, 7200, 14400, 28800),
#      decay 2k, 4k, 8k, 16k, 32k (full val) + parallel canonical 7-task eval on ALL 5 ckpts
#   3. 1/8 64k Extension: resume read-only from ../data_scaling_125/runs/f0.125_<ARM>_s0/states/step_028800.pt
#      into NEW dir runs/ext64k_f0.125_<ARM>_s0 -> stable 57,600 -> decay 64,000 + parallel 7-task eval
#   4. Memorization Diagnostic (50k train windows) for <ARM> fixed ckpts (11) + random s0 controls (11)
#   5. Atomic collection into results/unified/ + numerical summary tables
set -euo pipefail
cd "$(dirname "$0")"

ARM=${1:?Usage: bash run_arm_pipeline.sh <A1|A2>}
if [[ "$ARM" != "A1" && "$ARM" != "A2" ]]; then
  echo "ERROR: ARM must be A1 or A2 (got ${ARM})"
  exit 2
fi
ARM_LABEL=$([[ "$ARM" == "A1" ]] && echo "CPT (A1)" || echo "Scratch (A2)")

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

EVAL_GPU_WORKERS=${EVAL_GPU_WORKERS:-8}
TC_JOBS=${TC_JOBS:-12}
NUM_WORKERS=${NUM_WORKERS:-6}
DS125_RUNS="/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125/runs"

mkdir -p logs runs results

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
echo ">>> [RQ2 Probe: ${ARM_LABEL}] START at $(kst)"
echo ">>> host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY}"
echo ">>> eval_gpu_workers=${EVAL_GPU_WORKERS} tc_jobs=${TC_JOBS} num_workers=${NUM_WORKERS}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv

# ── 0. Verify fixed-mask determinism & random parity ─────────────────────────
echo ""
echo ">>> [0/4 ${ARM}] VERIFY FIXED MASK DETERMINISM at $(kst)"
"$PY" -u train_small_fast.py --seed 0 --batch-size 2048 verify-masks \
  --n-samples 10 --out "logs/verify_fixed_mask_${ARM}.json"

# ── 1. 1/8 Fixed-Mask (stable -> 28,800, decay 1k..32k, eval ALL 6) ─────────
RUN_125="runs/fixed_f0.125_${ARM}_s0"
echo ""
echo "=================================================================="
echo ">>> [1/4 ${ARM}] TRAIN 1/8 FIXED-MASK (${RUN_125}) at $(kst)"
echo "=================================================================="
"$PY" -u train_small_fast.py \
  --run-dir "${RUN_125}" \
  --arm "${ARM}" --seed 0 --data-frac 0.125 --mask-mode fixed \
  --peak-lr 1e-3 --batch-size 2048 --warmup 500 --num-workers "${NUM_WORKERS}" \
  stable --until 28800 --keep 900 1800 3600 7200 14400 28800

SPECS_125=()
for B in 1000 2000 4000 8000 16000 32000; do
  echo ">>> [1/4 ${ARM}] DECAY 1/8 fixed N=${B} at $(kst)"
  "$PY" -u train_small_fast.py \
    --run-dir "${RUN_125}" \
    --arm "${ARM}" --seed 0 --data-frac 0.125 --mask-mode fixed \
    --peak-lr 1e-3 --batch-size 2048 --warmup 500 --num-workers "${NUM_WORKERS}" \
    --no-prewarm \
    decay --budget "${B}"
  SPECS_125+=("fixed_f0.125_${ARM}_s0_N${B}:${RUN_125}/models/model_N$(printf '%06d' ${B}).pth")
done

echo ">>> [1/4 ${ARM}] PARALLEL 7-TASK EVAL: 1/8 FIXED-MASK (1k..32k, 6 ckpts) at $(kst)"
"$PY" -u eval_small_fast_parallel.py \
  --specs "${SPECS_125[@]}" \
  --out-dir results \
  --max-gpu-workers "${EVAL_GPU_WORKERS}" \
  --tc-jobs-per-ckpt "${TC_JOBS}"

# ── 2. Full (1.0) Fixed-Mask (stable -> 28,800, decay 2k..32k, eval ALL 5) ──
RUN_FULL="runs/fixed_f1.0_${ARM}_s0"
echo ""
echo "=================================================================="
echo ">>> [2/4 ${ARM}] TRAIN FULL (1.0) FIXED-MASK (${RUN_FULL}) at $(kst)"
echo "=================================================================="
"$PY" -u train_small_fast.py \
  --run-dir "${RUN_FULL}" \
  --arm "${ARM}" --seed 0 --data-frac 1.0 --mask-mode fixed \
  --peak-lr 1e-3 --batch-size 2048 --warmup 500 --num-workers "${NUM_WORKERS}" \
  --no-prewarm \
  stable --until 28800 --keep 1800 3600 7200 14400 28800

SPECS_FULL=()
for B in 2000 4000 8000 16000 32000; do
  echo ">>> [2/4 ${ARM}] DECAY FULL fixed N=${B} at $(kst)"
  "$PY" -u train_small_fast.py \
    --run-dir "${RUN_FULL}" \
    --arm "${ARM}" --seed 0 --data-frac 1.0 --mask-mode fixed \
    --peak-lr 1e-3 --batch-size 2048 --warmup 500 --num-workers "${NUM_WORKERS}" \
    --no-prewarm \
    decay --budget "${B}"
  SPECS_FULL+=("fixed_f1.0_${ARM}_s0_N${B}:${RUN_FULL}/models/model_N$(printf '%06d' ${B}).pth")
done

echo ">>> [2/4 ${ARM}] PARALLEL 7-TASK EVAL: FULL FIXED-MASK (2k..32k, 5 ckpts) at $(kst)"
"$PY" -u eval_small_fast_parallel.py \
  --specs "${SPECS_FULL[@]}" \
  --out-dir results \
  --max-gpu-workers "${EVAL_GPU_WORKERS}" \
  --tc-jobs-per-ckpt "${TC_JOBS}"

# ── 3. 1/8 64k Extension (read-only resume from step_028800.pt -> 57.6k -> 64k)
RUN_EXT="runs/ext64k_f0.125_${ARM}_s0"
INIT_STATE="${DS125_RUNS}/f0.125_${ARM}_s0/states/step_028800.pt"
echo ""
echo "=================================================================="
echo ">>> [3/4 ${ARM}] 1/8 64k EXTENSION (${RUN_EXT}) from ${INIT_STATE} at $(kst)"
echo "=================================================================="
"$PY" -u train_small_fast.py \
  --run-dir "${RUN_EXT}" \
  --arm "${ARM}" --seed 0 --data-frac 0.125 --mask-mode random \
  --peak-lr 1e-3 --batch-size 2048 --warmup 500 --num-workers "${NUM_WORKERS}" \
  --no-prewarm \
  --init-state "${INIT_STATE}" \
  stable --until 57600 --keep 57600

echo ">>> [3/4 ${ARM}] DECAY 1/8 N=64000 at $(kst)"
"$PY" -u train_small_fast.py \
  --run-dir "${RUN_EXT}" \
  --arm "${ARM}" --seed 0 --data-frac 0.125 --mask-mode random \
  --peak-lr 1e-3 --batch-size 2048 --warmup 500 --num-workers "${NUM_WORKERS}" \
  --no-prewarm \
  decay --budget 64000

echo ">>> [3/4 ${ARM}] PARALLEL 7-TASK EVAL: 1/8 64k (1 ckpt) at $(kst)"
"$PY" -u eval_small_fast_parallel.py \
  --specs "ext64k_f0.125_${ARM}_s0_N64000:${RUN_EXT}/models/model_N064000.pth" \
  --out-dir results \
  --max-gpu-workers 4 \
  --tc-jobs-per-ckpt 16

# ── 4. Memorization Diagnostic (own arm: 11 fixed + 11 random s0 controls) ───
echo ""
echo "=================================================================="
echo ">>> [4/4 ${ARM}] MEMORIZATION DIAGNOSTIC (50k train windows) & SUMMARY at $(kst)"
echo "=================================================================="
"$PY" -u eval_memorization.py \
  --arm "${ARM}" --n-windows 50000 --seed 0 --batch-size 2048

"$PY" -u collect_and_summarize.py

echo ""
echo "=================================================================="
echo ">>> [RQ2 Probe: ${ARM_LABEL}] ALL COMPLETE at $(kst)"
echo "=================================================================="
