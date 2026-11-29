#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0
if [ -z "${PYTHON:-}" ]; then
  if /mnt/workspace/jaechan_lee/project/cu128_env/bin/python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    PYTHON=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
  else
    PYTHON=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
  fi
fi
echo "Using PYTHON=$PYTHON on $(hostname)"
exec "$PYTHON" -u run_v3_eval.py "$@"
