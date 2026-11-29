#!/usr/bin/env bash
# 1) wait for next decay checkpoint save, stop Large Scratch s2 decay
# 2) Large CPT LR pilot (3e-5 1e-4 3e-4 1e-5, 1000 steps each)
# 3) resume Large Scratch s2 decay -> 64k, 7-task eval @64k
# 4) launch q2_unseen5 eval
set -uo pipefail
cd "$(dirname "$0")"
kst() { TZ=Asia/Seoul date '+%F %T KST'; }
HOST_SHORT=$(hostname | cut -d- -f1)
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
RUN_DIR=runs/large_scratch_lr3e-4_s2
PREFIX=large_scratch_lr3e-4_s2
SCR_LOG=logs/large_scratch_lr3e-4_s2_${HOST_SHORT}.log
LATEST=${RUN_DIR}/states/latest_decay_N064000.pt

echo "[$(kst)] (1) waiting for next decay checkpoint save"
M0=$(stat -c %Y "$LATEST")
for i in $(seq 1 120); do
  sleep 10
  M1=$(stat -c %Y "$LATEST" 2>/dev/null || echo "$M0")
  [[ "$M1" != "$M0" ]] && break
done
sleep 30   # let atomic save settle
echo "[$(kst)] latest_decay step: $($PY -c "import torch;print(torch.load('$LATEST',map_location='cpu',weights_only=False)['step'])")"
pkill -f "wait_scratch_s2_then_unseen5.sh" || true
pkill -f "run_large_scratch_64k.sh 3e-4 2" || true
pkill -f "train_large_scratch_wsd.py --run-dir ${RUN_DIR}" || true
for i in $(seq 1 60); do pgrep -f "train_large_scratch_wsd.py --run-dir ${RUN_DIR}" >/dev/null || break; sleep 5; done
pkill -9 -f "train_large_scratch_wsd.py --run-dir ${RUN_DIR}" || true
sleep 5
echo "[$(kst)] scratch s2 stopped"; nvidia-smi --query-gpu=memory.used --format=csv,noheader

echo "[$(kst)] (2) Large CPT LR pilot -> logs/large_cpt_lr_pilot_${HOST_SHORT}.log"
bash run_large_cpt_lr_pilot.sh > "logs/large_cpt_lr_pilot_${HOST_SHORT}.log" 2>&1
echo "[$(kst)] (2) pilot done"
sed -n '/LR PILOT SUMMARY/,$p' "logs/large_cpt_lr_pilot_${HOST_SHORT}.log"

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
