#!/usr/bin/env bash
# MOMENT-1-Large RQ2 (M, B, MB x CPT/Scratch) Shared Atomic-Lock Queue Runner (1k..32k, 64k-extensible)
#
# Features:
#   - Multi-server safe: atomic mkdir locks under runs/.locks/ automatically load-balance jobs across
#     server01, server02, server03 as each server becomes free.
#   - Default priority order: B:CPT MB:CPT B:SCR MB:SCR M:CPT M:SCR (6 runs, seed=0, lr=3e-4).
#   - Configurable MB corpus size via MB_MODE:
#       * MB_MODE=2M (default): 1M M + 1M B = 2M windows (exact Small RQ2 cache MB_v2_seq512)
#       * MB_MODE=1M:           500k M + 500k B = 1M windows (stratified fixed subset, tagged MB1M)
#   - Configurable max budget via MAX_BUDGET:
#       * MAX_BUDGET=32000 (default): stable -> 28,800; decay & 7-task fast eval for 1k..32k
#       * MAX_BUDGET=64000:           resumes from step_028800 -> 57,600; decay & eval up to 64k
#
# Usage:
#   # Pull from shared default 6-run queue (1k..32k, MB=2M):
#   bash run_large_rq2_queue.sh
#
#   # Or specify MB=1M (500k M + 500k B):
#   MB_MODE=1M bash run_large_rq2_queue.sh
#
#   # Or pass an explicit subset/order of jobs:
#   bash run_large_rq2_queue.sh B:CPT B:SCR
set -euo pipefail
cd "$(dirname "$0")"

SEED=${SEED:-0}
PEAK_LR=${PEAK_LR:-3e-4}
WARMUP=${WARMUP:-500}
MB=${MB:-1024}
MB_MODE=${MB_MODE:-2M}
MAX_BUDGET=${MAX_BUDGET:-32000}

if [[ "$MB_MODE" != "2M" && "$MB_MODE" != "1M" ]]; then
  echo "ERROR: MB_MODE must be 2M or 1M (got ${MB_MODE})"
  exit 2
fi

if [[ "$MAX_BUDGET" == "32000" ]]; then
  UNTIL=28800
  KEEP=(900 1800 3600 7200 14400 28800)
  BUDGETS=(1000 2000 4000 8000 16000 32000)
elif [[ "$MAX_BUDGET" == "64000" ]]; then
  UNTIL=57600
  KEEP=(900 1800 3600 7200 14400 28800 57600)
  BUDGETS=(1000 2000 4000 8000 16000 32000 64000)
elif [[ "$MAX_BUDGET" == "16000" ]]; then
  UNTIL=14400
  KEEP=(900 1800 3600 7200 14400)
  BUDGETS=(1000 2000 4000 8000 16000)
else
  echo "ERROR: MAX_BUDGET must be 16000, 32000, or 64000 (got ${MAX_BUDGET})"
  exit 2
fi

if [[ $# -gt 0 ]]; then
  JOBS=("$@")
else
  JOBS=(B:CPT MB:CPT B:SCR MB:SCR M:CPT M:SCR)
fi

CACHE_ROOT="/mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy/cache"
EVAL_SCRIPT="/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/eval_large_ckpt_fast.py"
RES_ROOT="$(pwd)/results"
LOCK_ROOT="$(pwd)/runs/.locks"
DONE_ROOT="$(pwd)/runs/.done"

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

mkdir -p logs runs results "${LOCK_ROOT}" "${DONE_ROOT}"

# Auto-select Python with CUDA support (prefer cu128_env for FastT5/compile parity)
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

CURRENT_LOCK=""
cleanup_lock() {
  if [[ -n "${CURRENT_LOCK}" && -d "${CURRENT_LOCK}" ]]; then
    rm -rf "${CURRENT_LOCK}"
  fi
}
trap cleanup_lock EXIT INT TERM

echo "=================================================================="
echo ">>> [Large RQ2 Queue] START at $(kst)"
echo ">>> host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY}"
echo ">>> max_budget=${MAX_BUDGET} mb_mode=${MB_MODE} lr=${PEAK_LR} seed=${SEED} jobs=(${JOBS[*]})"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv

for JOB in "${JOBS[@]}"; do
  CORPUS=${JOB%%:*}
  INIT=${JOB#*:}
  case "$INIT" in
    CPT) ARM="A1"; ARM_NAME="cpt" ;;
    SCR) ARM="A2"; ARM_NAME="scratch" ;;
    *) echo "ERROR: bad init '${INIT}' in job '${JOB}' (expected CPT or SCR)"; exit 2 ;;
  esac
  case "$CORPUS" in
    R|M|B|RM|RB|MB) CACHE="${CACHE_ROOT}/${CORPUS}_v2_seq512" ;;
    RMB)            CACHE="${CACHE_ROOT}/rmb_v2_seq512" ;;
    *) echo "ERROR: bad corpus '${CORPUS}' in job '${JOB}'"; exit 2 ;;
  esac

  EXTRA_ARGS=()
  CORPUS_TAG="${CORPUS}"
  if [[ "$CORPUS" == "MB" && "$MB_MODE" == "1M" ]]; then
    CORPUS_TAG="MB1M"
    EXTRA_ARGS+=(--subset-per-field 500000)
  fi

  TAG="large_rq2_${CORPUS_TAG}_${ARM_NAME}_lr${PEAK_LR}_s${SEED}"
  RUN_DIR="runs/${TAG}"
  DONE_FILE="${DONE_ROOT}/${TAG}_N${MAX_BUDGET}.done"
  LOCK_DIR="${LOCK_ROOT}/${TAG}.lock"

  if [[ -f "${DONE_FILE}" ]]; then
    echo ">>> [SKIP DONE] ${TAG} (already complete up to N=${MAX_BUDGET}) at $(kst)"
    continue
  fi

  if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
    OWNER=$(cat "${LOCK_DIR}/owner" 2>/dev/null || echo "unknown")
    echo ">>> [SKIP LOCKED] ${TAG} (owner: ${OWNER}) at $(kst)"
    continue
  fi
  CURRENT_LOCK="${LOCK_DIR}"
  echo "$(hostname) gpu=${CUDA_VISIBLE_DEVICES} pid=$$ started=$(kst)" > "${LOCK_DIR}/owner"

  echo ""
  echo "=================================================================="
  echo ">>> [CLAIMED] ${TAG} (corpus=${CORPUS}, cache=${CACHE}, extra=${EXTRA_ARGS[*]:-none}) at $(kst)"
  echo "=================================================================="

  # 1. Stable phase
  echo ">>> [1/2 STABLE] ${TAG} -> ${UNTIL} (keep: ${KEEP[*]}) at $(kst)"
  "$PY" -u train_large_rq2_fast.py \
    --run-dir "${RUN_DIR}" \
    --corpus "${CORPUS}" \
    --arm "${ARM}" \
    --cache "${CACHE}" \
    --seed "${SEED}" \
    --peak-lr "${PEAK_LR}" \
    --warmup "${WARMUP}" \
    --micro-batch-size "${MB}" \
    "${EXTRA_ARGS[@]}" \
    stable --until "${UNTIL}" --keep "${KEEP[@]}"
  echo ">>> [1/2 STABLE] DONE ${TAG} at $(kst)"

  # 2. Decay + Fast 7-Task Eval per budget
  LOCAL_CACHE="/tmp/jaechan_large_rq2_eval_${TAG}_$$"
  COMPARE_SO_FAR=()
  for B in "${BUDGETS[@]}"; do
    LABEL="${TAG}_N${B}"
    CKPT=$(printf "%s/models/model_N%06d.pth" "${RUN_DIR}" "${B}")
    COMPARE_SO_FAR+=("${LABEL}")

    echo ""
    echo ">>> [2/2 DECAY] ${LABEL} (budget=${B}) at $(kst)"
    "$PY" -u train_large_rq2_fast.py \
      --run-dir "${RUN_DIR}" \
      --corpus "${CORPUS}" \
      --arm "${ARM}" \
      --cache "${CACHE}" \
      --seed "${SEED}" \
      --peak-lr "${PEAK_LR}" \
      --warmup "${WARMUP}" \
      --micro-batch-size "${MB}" \
      --no-prewarm \
      "${EXTRA_ARGS[@]}" \
      decay --budget "${B}"

    echo ">>> [2/2 EVAL 7-TASK FAST] ${LABEL} at $(kst)"
    "$PY" -u "${EVAL_SCRIPT}" \
      --label "${LABEL}" \
      --checkpoint "${CKPT}" \
      --res-root "${RES_ROOT}" \
      --local-cache "${LOCAL_CACHE}" \
      --compare-labels "${COMPARE_SO_FAR[@]}"
  done
  rm -rf "${LOCAL_CACHE}"

  echo "completed $(kst) on $(hostname)" > "${DONE_FILE}"
  rm -rf "${LOCK_DIR}"
  CURRENT_LOCK=""
  echo ">>> [FINISHED JOB] ${TAG} (1k..${MAX_BUDGET}) at $(kst)"
done

echo ""
echo "=================================================================="
echo ">>> [Large RQ2 Queue] ALL AVAILABLE JOBS COMPLETE on $(hostname) at $(kst)"
echo "=================================================================="
