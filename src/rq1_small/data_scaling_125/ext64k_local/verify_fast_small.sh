#!/usr/bin/env bash
# Equivalence check: FAST decay N=32000 from the original step_028800 state, compare with original N032000 val.
set -uo pipefail
V=/workspace/jaechan_lee_local/data_scaling_125/verify_fast
LB=/workspace/jaechan_lee_local
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$LB/tmp TRITON_CACHE_DIR=$LB/cache/triton TORCHINDUCTOR_CACHE_DIR=$LB/cache/inductor
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
cd $V
for r in ${ARMS:-A1 A2}; do
  echo ">>> verify $r start $(TZ=Asia/Seoul date '+%T KST')"
  $PY -u $LB/scripts/train_125_fast.py --run-dir $V/f0.125_${r}_s0 --arm $r --seed 0 --data-frac 0.125 \
     --warmup 500 --peak-lr 1e-3 --no-prewarm decay --budget 32000
  echo ">>> verify $r rc=$? end $(TZ=Asia/Seoul date '+%T KST')"
done
