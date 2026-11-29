#!/usr/bin/env bash
# Wait for running Large CPT 3e-4 s0 32k (+eval), then resume Scratch s2 decay -> 64k + 64k eval. (q2_unseen5 removed: running on another server)
set -uo pipefail
cd "$(dirname "$0")"
kst() { TZ=Asia/Seoul date '+%F %T KST'; }
HOST_SHORT=$(hostname | cut -d- -f1)
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
RUN_DIR=runs/large_scratch_lr3e-4_s2
PREFIX=large_scratch_lr3e-4_s2
SCR_LOG=logs/large_scratch_lr3e-4_s2_${HOST_SHORT}.log
echo "[$(kst)] (A) waiting for running CPT 3e-4 32k (run_large_cpt_64k.sh) to finish"
while pgrep -f "bash run_large_cpt_64k.sh" >/dev/null; do sleep 30; done
echo "[$(kst)] (A) CPT 3e-4 32k exited"; tail -3 logs/large_cpt_lr3e-4_s0_${HOST_SHORT}.log
echo "[$(kst)] (3) resume scratch s2 decay -> 64k (appending to ${SCR_LOG})"
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface HF_HUB_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
echo ">>> [RESUME after CPT 3e-4 32k] Decay 57,600 -> 64,000 $(kst)" >> "$SCR_LOG"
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

