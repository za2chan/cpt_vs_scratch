#!/usr/bin/env bash
# Replaces run_cpt_pilot_then_resume_s2.sh after step (1):
# wait for running CPT pilot (1e-5) -> CPT pilot lr=1e-3 -> 5-LR summary -> resume Scratch s2 decay -> 64k eval -> q2_unseen5
set -uo pipefail
cd "$(dirname "$0")"
kst() { TZ=Asia/Seoul date '+%F %T KST'; }
HOST_SHORT=$(hostname | cut -d- -f1)
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
RUN_DIR=runs/large_scratch_lr3e-4_s2
PREFIX=large_scratch_lr3e-4_s2
SCR_LOG=logs/large_scratch_lr3e-4_s2_${HOST_SHORT}.log
PILOT_LOG=logs/large_cpt_lr_pilot_${HOST_SHORT}.log

echo "[$(kst)] (2a) waiting for running CPT pilot (1e-5) to finish"
while pgrep -f "bash run_large_cpt_lr_pilot.sh" >/dev/null; do sleep 30; done
echo "[$(kst)] (2a) done"; sed -n '/LR PILOT SUMMARY/,$p' "$PILOT_LOG"

echo "[$(kst)] (2b) CPT pilot lr=1e-3 -> ${PILOT_LOG} (append)"
LRS="1e-3" bash run_large_cpt_lr_pilot.sh >> "$PILOT_LOG" 2>&1
echo "[$(kst)] (2b) done"

echo "================ CPT LR PILOT SUMMARY (all 5) ================" | tee -a "$PILOT_LOG"
"$PY" - << 'PYEOF' | tee -a "$PILOT_LOG"
import json
from pathlib import Path
import numpy as np
for lr in ['1e-5', '3e-5', '1e-4', '3e-4', '1e-3']:
    d = Path(f'runs/cpt_pilot/A1_large_s0_lr{lr}/logs')
    ld = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    s, v = ld(d / 'steps_stable.jsonl'), ld(d / 'val_full.jsonl')
    if not s:
        print(f'  lr={lr:6s} | no steps'); continue
    g = np.array([r['grad_norm'] for r in s])
    val = f"{v[-1]['val_loss']:.6f}" if v else 'FAILED/DIVERGED'
    print(f"  lr={lr:6s} | steps={len(s):4d} | last50_train={np.mean([r['loss'] for r in s[-50:]]):.5f} | "
          f"full_val={val:>15s} | gnorm_p50={np.median(g):.3f} max={g.max():.3f} clip%={100*(g>1).mean():.1f}")
PYEOF

echo "[$(kst)] (3) resume scratch s2 decay -> 64k (appending to ${SCR_LOG})"
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface HF_HUB_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
echo ">>> [RESUME after CPT LR pilot] Decay 57,600 -> 64,000 $(kst)" >> "$SCR_LOG"
if ! "$PY" train_large_scratch_wsd.py --run-dir "$RUN_DIR" --seed 2 --peak-lr 3e-4 --no-prewarm \
     decay --budget 64000 >> "$SCR_LOG" 2>&1; then
  echo "[$(kst)] decay resume FAILED -> stop"; exit 1
fi
echo ">>> [STAGE 2/2] 7-Task Downstream Eval @ 64k" >> "$SCR_LOG"
if ! "$PY" eval_large_ckpt.py --label "${PREFIX}_N64000" \
     --checkpoint "${RUN_DIR}/models/model_N064000.pth" \
     --compare-labels "large_cpt_lr1e-5_s0_N32000" "large_cpt_lr1e-5_s0_N64000" "${PREFIX}_N32000" "${PREFIX}_N64000" \
     >> "$SCR_LOG" 2>&1; then
  echo "[$(kst)] 64k eval FAILED -> stop"; exit 1
fi
echo ">>> [large_scratch_64k] ALL STAGES (32k + 64k) COMPLETE" >> "$SCR_LOG"
echo "[$(kst)] (3) scratch s2 64k done"

echo "[$(kst)] (4) launching q2_unseen5"
cd /mnt/workspace/jaechan_lee/project/final_encoder_evaluation
nohup $PY /mnt/workspace/jaechan_lee/project/final_encoder_evaluation/scripts/eval_q2_unseen5.py \
  > /mnt/workspace/jaechan_lee/project/final_encoder_evaluation/logs/q2_unseen5.log 2>&1 < /dev/null &
echo "[$(kst)] q2_unseen5 PID $!"
