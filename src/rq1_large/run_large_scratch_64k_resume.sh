#!/usr/bin/env bash
# Resume A2_large scratch (lr 3e-4, seed 0) Stage 2 only, on any server with /mnt/workspace + /mnt/data NFS.
# Moved from server02 at step 50,150 (2026-11-25 02:49 KST) due to GPU contention; resumes from
# states/latest_stable.pt (step 50,000). 32k decay + 32k eval already done (not re-run).
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k
#   nohup bash run_large_scratch_64k_resume.sh > logs/large_scratch_lr3e-4_s0_resume_$(hostname | cut -d- -f1).log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
PEAK_LR=3e-4; SEED=0
RUN_DIR="runs/large_scratch_lr${PEAK_LR}_s${SEED}"; PREFIX="large_scratch_lr${PEAK_LR}_s${SEED}"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python   # same env as original run (identity check incl. torch)
echo ">>> [large_scratch_64k RESUME] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} start=$(TZ=Asia/Seoul date '+%F %T KST')"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

echo ">>> [STAGE 2/2] Stable -> 57,600 (resume from latest_stable.pt)"
"$PY" train_large_scratch_wsd.py --run-dir "$RUN_DIR" --seed $SEED --peak-lr $PEAK_LR \
  stable --until 57600 --keep 57600

echo ">>> [STAGE 2/2] Decay 57,600 -> 64,000"
"$PY" train_large_scratch_wsd.py --run-dir "$RUN_DIR" --seed $SEED --peak-lr $PEAK_LR --no-prewarm \
  decay --budget 64000

echo ">>> [STAGE 2/2] 7-Task Downstream Eval @ 64k"
"$PY" eval_large_ckpt.py --label "${PREFIX}_N64000" --checkpoint "${RUN_DIR}/models/model_N064000.pth" \
  --compare-labels "large_cpt_lr1e-5_s0_N32000" "large_cpt_lr1e-5_s0_N64000" "${PREFIX}_N32000" "${PREFIX}_N64000"
echo ">>> [large_scratch_64k RESUME] ALL DONE $(TZ=Asia/Seoul date '+%F %T KST')"
