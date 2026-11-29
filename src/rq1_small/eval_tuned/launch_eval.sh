#!/usr/bin/env bash
# Usage: bash launch_eval.sh LABEL CHECKPOINT [extra run_eval_tuned.py arguments]
#   CHECKPOINT is 'vanilla' or a .pth path. Run from any directory.
set -euo pipefail
cd "$(dirname "$0")"
LABEL=${1:?Usage: bash launch_eval.sh LABEL CHECKPOINT [args]}
CHECKPOINT=${2:?Usage: bash launch_eval.sh LABEL CHECKPOINT [args]}
shift 2
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export PYTHONHASHSEED=0
PYTHON=${PYTHON:-/mnt/workspace/jaechan_lee/project/nomax_env/bin/python}
mkdir -p logs
exec "$PYTHON" -u run_eval_tuned.py --label "$LABEL" --checkpoint "$CHECKPOINT" "$@"
