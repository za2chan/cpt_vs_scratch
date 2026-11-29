#!/usr/bin/env bash
# 2026-11-17 LR probe chain (server03, one GPU): wait for train/run_lr_probe.sh, build + verify the 9-row manifest,
# Pile forgetting loss (07_eval_pile.py, waits for the Pile cache), then the 3 standard downstream evals (shard 6, one CNC pass).
set -uo pipefail
cd /mnt/workspace/jaechan_lee/project/final_encoder_evaluation
MS=/mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
LOG=logs/lr_probe_eval_$(hostname | cut -d- -f1).log
echo ">>> lr_probe eval chain $(date -u +%FT%TZ)" | tee -a $LOG
until grep -q '^lr_probe done' $MS/logs/lr_probe_server03.log; do sleep 60; done
grep FAILED $MS/logs/lr_probe_server03.log && { echo "training FAILED, stop" | tee -a $LOG; exit 1; }
echo ">>> manifest $(date -u +%FT%TZ)" | tee -a $LOG
HF_HUB_OFFLINE=1 $PY scripts/04_add_lr_probe.py >> $LOG 2>&1 || { echo "manifest FAILED" | tee -a $LOG; exit 1; }
( until [ -f $MS/cache/pile_official_seq512/cache_config.json ]; do sleep 60; done
  echo ">>> pile loss $(date -u +%FT%TZ)" | tee -a $LOG
  cd $MS && HF_HUB_OFFLINE=1 HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface $PY -u scripts/07_eval_pile.py >> /mnt/workspace/jaechan_lee/project/final_encoder_evaluation/$LOG 2>&1 \
    && echo ">>> pile loss done $(date -u +%FT%TZ)" || echo "pile FAILED" ) &
echo ">>> downstream shard 6 $(date -u +%FT%TZ)" | tee -a $LOG
CHUNK=9 bash run_shard.sh 6
wait
echo ">>> lr_probe eval chain done $(date -u +%FT%TZ)" | tee -a $LOG
