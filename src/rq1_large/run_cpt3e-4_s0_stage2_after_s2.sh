#!/usr/bin/env bash
# After Scratch s2 64k chain finishes: replot, then Large CPT lr=3e-4 s0 stage 2 (28.8k -> 57.6k stable, decay -> 64k, 7-task eval @64k)
set -uo pipefail
cd "$(dirname "$0")"
kst() { TZ=Asia/Seoul date '+%F %T KST'; }
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
RUN_DIR=runs/large_cpt_lr3e-4_s0
PREFIX=large_cpt_lr3e-4_s0
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface HF_HUB_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0

echo "[$(kst)] waiting for scratch s2 chain (run_resume_s2_after_cpt3e-4.sh) to finish"
while pgrep -f "bash run_resume_s2_after_cpt3e-4.sh" >/dev/null; do sleep 30; done
echo "[$(kst)] scratch s2 chain exited"; tail -2 logs/cpt_pilot_then_resume_s2_server02.log
"$PY" plot_large_cpt_lr_vs_scratch.py 2>&1 | tail -9

echo ">>> [STAGE 2/2] Stable 28,800 -> 57,600 (keeping 57,600) $(kst)"
"$PY" train_large_wsd.py --run-dir "$RUN_DIR" --seed 0 --peak-lr 3e-4 \
  stable --until 57600 --keep 57600 || { echo "[$(kst)] stable FAILED"; exit 1; }
echo ">>> [STAGE 2/2] Decay 57,600 -> 64,000 $(kst)"
"$PY" train_large_wsd.py --run-dir "$RUN_DIR" --seed 0 --peak-lr 3e-4 --no-prewarm \
  decay --budget 64000 || { echo "[$(kst)] decay FAILED"; exit 1; }
echo ">>> [STAGE 2/2] 7-Task Downstream Eval @ 64k $(kst)"
"$PY" eval_large_ckpt.py --label "${PREFIX}_N64000" \
  --checkpoint "${RUN_DIR}/models/model_N064000.pth" \
  --compare-labels "large_cpt_lr1e-5_s0_N64000" "large_scratch_lr3e-4_s0_N64000" "large_scratch_lr3e-4_s1_N64000" \
                   "large_scratch_lr3e-4_s2_N64000" "${PREFIX}_N32000" "${PREFIX}_N64000" || { echo "[$(kst)] eval FAILED"; exit 1; }
echo ">>> [large_cpt_64k] ALL STAGES (32k + 64k) COMPLETE $(kst)"
"$PY" plot_large_cpt_lr_vs_scratch.py 2>&1 | tail -9
