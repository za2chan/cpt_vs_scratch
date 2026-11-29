#!/usr/bin/env bash
# Fast LR pilot for MOMENT-1-Large Scratch (A2_large): 1,000 steps per LR (1e-4, 3e-4, 1e-3).
# Total ~2 hours on 1x H200. Logs full val loss at step 1,000 and handles divergence cleanly.
#
# Usage (on server02 once 8k eval finishes):
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k
#   nohup bash run_large_scratch_lr_pilot.sh > logs/large_scratch_lr_pilot_$(hostname | cut -d- -f1).log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")"

LRS="${LRS:-1e-4 3e-4 1e-3}"
STEPS="${STEPS:-1000}"
SEED="${SEED:-0}"

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

mkdir -p logs runs/scratch_pilot

PY_NOMAX=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
PY_CU128=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
if "$PY_NOMAX" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  PY=$PY_NOMAX
else
  PY=$PY_CU128
fi

echo ">>> [large_scratch LR pilot] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} lrs=[${LRS}] steps=${STEPS} py=${PY}"

FIRST=1
for LR in ${LRS}; do
  echo ""
  echo "============================================================"
  echo ">>> LR PILOT: A2_large lr=${LR} (${STEPS} steps)"
  echo "============================================================"
  PREWARM_FLAG=""
  if [[ "$FIRST" == "0" ]]; then
    PREWARM_FLAG="--no-prewarm"
  fi
  FIRST=0

  # shellcheck disable=SC2086
  if "$PY" train_large_scratch_wsd.py \
      --run-dir "runs/scratch_pilot/A2_large_s${SEED}_lr${LR}" \
      --seed "${SEED}" \
      --peak-lr "${LR}" \
      --val-every 500 \
      --save-every 0 \
      ${PREWARM_FLAG} \
      stable --until "${STEPS}" --keep "${STEPS}"; then
    echo ">>> LR=${LR} FINISHED cleanly"
  else
    echo ">>> LR=${LR} FAILED/DIVERGED (exit $?)"
  fi
done

echo ""
echo "================ LR PILOT SUMMARY ================"
"$PY" - "${LRS}" "${SEED}" << 'PYEOF'
import json, sys
from pathlib import Path
import numpy as np

lrs = sys.argv[1].split()
seed = sys.argv[2]
for lr in lrs:
    rdir = Path(f'runs/scratch_pilot/A2_large_s{seed}_lr{lr}')
    vf = rdir / 'logs/val_full.jsonl'
    sf = rdir / 'logs/steps_stable.jsonl'
    val = None
    if vf.exists():
        lines = [json.loads(l) for l in vf.read_text().splitlines() if l.strip()]
        if lines:
            val = lines[-1]['val_loss']
    tr, gmax, n_steps = None, None, 0
    if sf.exists():
        recs = [json.loads(l) for l in sf.read_text().splitlines() if l.strip()]
        n_steps = len(recs)
        if recs:
            tr = float(np.mean([r['loss'] for r in recs[-50:]]))
            gmax = float(max(r['grad_norm'] for r in recs))
    v_str = f'{val:.6f}' if val is not None else 'FAILED/DIVERGED'
    t_str = f'{tr:.5f}' if tr is not None else '-'
    g_str = f'{gmax:.3f}' if gmax is not None else '-'
    print(f'  lr={lr:6s} | steps={n_steps:4d} | last50_train={t_str:>8s} | full_val={v_str:>15s} | max_gnorm={g_str}')
PYEOF
echo "=================================================="
