#!/usr/bin/env bash
set -euo pipefail
cd /mnt/workspace/jaechan_lee/project/turning_chatter_eval; source ../cu128_env/bin/activate
export HF_HUB_OFFLINE=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 CUDA_VISIBLE_DEVICES=0
K=$(cat config/ext_encoders.txt)
echo ">>> embed $(date -u +%FT%TZ)"; python scripts/02_embed.py $K > logs/embed_ext.log 2>&1
echo ">>> eval $(date -u +%FT%TZ)"; python -W ignore scripts/03_evaluate.py $K > logs/eval_ext.log 2>&1
echo ">>> DONE $(date -u +%FT%TZ)"
