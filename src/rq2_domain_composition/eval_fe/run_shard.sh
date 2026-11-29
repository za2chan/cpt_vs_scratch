#!/usr/bin/env bash
# Usage: bash run_shard.sh <1|2|3>     (run inside tmux/nohup on server01/02/03; one GPU)
# Extracts embeddings in chunks of 6 checkpoints (one CNC pass per chunk; finished chunks are cache hits on restart),
# then fits the heads for that chunk on CPU in the background while the next chunk extracts.
set -euo pipefail
S=$1; cd /mnt/workspace/jaechan_lee/project/final_encoder_evaluation
source ../cu128_env/bin/activate
export HF_HUB_OFFLINE=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
H=$(hostname | cut -d- -f1); LOG=logs/shard${S}_${H}.log
echo ">>> shard $S on $(hostname) $(date -u +%FT%TZ)" | tee -a $LOG
python scripts/shards.py $S ${CHUNK:-6} | { while read -r KEYS; do
  echo ">>> embed $KEYS $(date -u +%FT%TZ)" | tee -a $LOG
  python scripts/20_embed.py $KEYS >> $LOG 2>&1
  echo ">>> eval  $KEYS $(date -u +%FT%TZ)" | tee -a $LOG
  python scripts/30_evaluate.py $KEYS >> logs/eval_shard${S}_${H}.log 2>&1 &
done; wait; }
echo ">>> shard $S done $(date -u +%FT%TZ)" | tee -a $LOG
