#!/usr/bin/env bash
# Usage: bash run_scr_ext_eval.sh <4|5>   (2026-11-14 Scratch N=32k/64k extension, 7 checkpoints per server, one GPU)
#   4 = R, M, RM (32k+64k) + RMB 32k      5 = B, RB, MB (32k+64k) + RMB 64k
# 1) embeddings + the 3 standard downstream evals (Paderborn, CNC, McMaster) via run_shard.sh, one CNC pass (CHUNK=7)
# 2) CNC r-RUL with the 42-d block (40 vibration stats + NumberOfCycle + RDOC) + embedding, same head as all72
# Re-running skips cached embeddings and finished per-encoder fits.
set -euo pipefail
S=$1; cd /mnt/workspace/jaechan_lee/project/final_encoder_evaluation
H=$(hostname | cut -d- -f1); LOG=logs/scr_ext_eval_s${S}_${H}.log
echo ">>> scr_ext eval shard $S on $(hostname) $(date -u +%FT%TZ)" | tee -a $LOG
CHUNK=7 bash run_shard.sh $S
KEYS=$(../cu128_env/bin/python scripts/shards.py $S 7)
echo ">>> cnc stats42+emb $KEYS $(date -u +%FT%TZ)" | tee -a $LOG
cd ../downstream_pilots/cnc_milling/followup_rul_process/scr_ext_process_stats_embedding
../../../../cu128_env/bin/python -I run_scr_ext.py run $KEYS 2>&1 | tee -a /mnt/workspace/jaechan_lee/project/final_encoder_evaluation/$LOG
echo ">>> scr_ext eval shard $S done $(date -u +%FT%TZ)" | tee -a /mnt/workspace/jaechan_lee/project/final_encoder_evaluation/$LOG
