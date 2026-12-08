#!/usr/bin/env bash
# MOMENT-1-Small 0.125 Data-Scaling — 64k extension of a finished 1k..32k run, LOCAL storage.
# Same code/protocol as data_scaling_125/run_phase{1,2}*.sh (train_125.py, lr=1e-3, warmup 500):
#   copy run.json + logs + states/step_028800.pt from the mount, stable 28,800 -> 57,600 (keep 57600),
#   decay N=64000, then eval with eval_125.py (5 Table-7 tasks + legacy TC ext + McMaster) and
#   Q2 Turning Chatter via eval_tc_q2_cpu.py (module globals redirected to local paths, code unchanged).
# Training uses the FAST wrapper scripts/train_125_fast.py (FastT5 + torch.compile + fused AdamW; verified
#   2026-12-08 vs original N32000 val: A1 s0 0.226239 -> 0.226035, A2 s0 0.227803 -> 0.228011).
# Usage: bash run_small_125_ext64k_local.sh <A1|A2> <SEED> [all|train|eval]
set -euo pipefail
ARM=${1:?arm A1|A2}; SEED=${2:?seed}; MODE=${3:-all}
FRAC=0.125; LR=1e-3; WARMUP=500
TAG="f${FRAC}_${ARM}_s${SEED}"
MNT_DS=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125
LBASE=/workspace/jaechan_lee_local
LDS=${LBASE}/data_scaling_125
RUN_DIR=${LDS}/runs/${TAG}
OUT_DIR=${LDS}/results

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${LBASE}/tmp TRITON_CACHE_DIR=${LBASE}/cache/triton TORCHINDUCTOR_CACHE_DIR=${LBASE}/cache/inductor
export MPLCONFIGDIR=${LBASE}/tmp
mkdir -p "${RUN_DIR}/states" "${RUN_DIR}/models" "${RUN_DIR}/logs" "${OUT_DIR}" "${TMPDIR}" "${LDS}/logs"
cd "${LDS}"

# same interpreter preference as run_phase2_s12.sh (nomax first)
PY_NOMAX=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
PY_CU128=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif "$PY_NOMAX" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then PY="$PY_NOMAX"; else PY="$PY_CU128"; fi

kst() { TZ=Asia/Seoul date '+%F %T KST'; }
train() { "$PY" -u "${LBASE}/scripts/train_125_fast.py" --run-dir "${RUN_DIR}" --arm "${ARM}" --seed "${SEED}" \
  --data-frac "${FRAC}" --warmup "${WARMUP}" --peak-lr "${LR}" "$@"; }

echo "=================================================================="
echo ">>> [Small 0.125 LOCAL ext64k ${TAG}] START at $(kst) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} py=${PY}"
echo "=================================================================="

SRC=${MNT_DS}/runs/${TAG}
if [[ ! -f "${RUN_DIR}/run.json" ]]; then
  cp "${SRC}/run.json" "${RUN_DIR}/run.json"
  for f in val_full.jsonl timing_stable_0_28800.json; do cp "${SRC}/logs/$f" "${RUN_DIR}/logs/$f" || true; done
fi
for f in states/step_028800.pt models/model_N032000.pth; do
  [[ -f "${RUN_DIR}/$f" ]] || { cp "${SRC}/$f" "${RUN_DIR}/$f.tmp" && mv "${RUN_DIR}/$f.tmp" "${RUN_DIR}/$f"; }
done

if [[ "$MODE" != eval ]]; then
echo ">>> [1/3 STABLE] 28,800 -> 57,600 at $(kst)"
train stable --until 57600 --keep 57600
echo ">>> [2/3 DECAY] N=64000 at $(kst)"
train --no-prewarm decay --budget 64000
fi
if [[ "$MODE" != train ]]; then

echo ">>> [3/3 EVAL] eval_125.py N64000 at $(kst)"
"$PY" -u "${MNT_DS}/eval_125.py" --run-dir "${RUN_DIR}" --label-prefix "${TAG}" --budgets 64000 \
  --out-dir "${OUT_DIR}" --local-cache "${TMPDIR}/small_eval_${TAG}_$$"
rm -rf "${TMPDIR}/small_eval_${TAG}_$$"

echo ">>> [3/3 EVAL] Q2 Turning Chatter N64000 at $(kst)"
"$PY" -u - "${TAG}" "${ARM}" "${SEED}" <<'PYEOF'
import importlib.util, sys
from pathlib import Path
tag, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = importlib.util.spec_from_file_location(
    'tcq2', '/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125/eval_tc_q2_cpu.py')
m = importlib.util.module_from_spec(spec); sys.modules['tcq2'] = m; spec.loader.exec_module(m)  # registered so fork-pool workers can unpickle its functions
LDS = Path('/workspace/jaechan_lee_local/data_scaling_125')
m.DS = LDS
m.OUT = LDS / 'results/turning_chatter_q2' / tag          # per-run dir: the script rewrites its summary CSVs
m.EMB_DIR = m.OUT / 'emb_cache'; m.OOF_DIR = m.OUT / 'oof'
m.EMB_DIR.mkdir(parents=True, exist_ok=True); m.OOF_DIR.mkdir(parents=True, exist_ok=True)
m.BUDGETS, m.SEEDS, m.ARMS = [64000], [seed], [arm]
m.run_embed_gpu()
m.run_cv_cpu(16)
PYEOF
fi

echo "=================================================================="
echo ">>> [Small 0.125 LOCAL ext64k ${TAG}] ${MODE} COMPLETE at $(kst)"
echo "=================================================================="
