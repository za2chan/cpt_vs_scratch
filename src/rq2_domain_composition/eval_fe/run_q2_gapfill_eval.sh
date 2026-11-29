#!/usr/bin/env bash
# 2026-11-21 Q2 gap-fill downstream eval (Turning Chatter + McMaster only; CNC/Paderborn NOT run, user decision).
# Waits for the server1-role training launcher (PID arg) to exit cleanly, builds/verifies the 90-row manifest,
# then McMaster (embed GPU + heads CPU) -> Turning Chatter (embed GPU, then CPU eval with BLAS threads=1, n_jobs 16).
# Usage: nohup setsid bash run_q2_gapfill_eval.sh <train_launcher_pid> >> logs/q2_gapfill_eval_server02.log 2>&1 < /dev/null &
set -uo pipefail
PRJ=/mnt/workspace/jaechan_lee/project; FE=$PRJ/final_encoder_evaluation; TC=$PRJ/turning_chatter_eval
TRAIN_LOG=$PRJ/manufacturing_adaptation_strategy/logs/q2_gapfill_mbb_server01.log
PY=$PRJ/cu128_env/bin/python
export HF_HUB_OFFLINE=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
stamp() { date -u +%FT%TZ; }
WAIT_PID=${1:-}
if [ -n "$WAIT_PID" ]; then
  echo ">>> waiting for training launcher pid $WAIT_PID $(stamp)"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
if ! grep -q ">>> MB:CPT:2 done" "$TRAIN_LOG" || tail -n 400 "$TRAIN_LOG" | grep -qE "FAILED|Traceback"; then
  echo ">>> training did not finish cleanly (no 'MB:CPT:2 done' or FAILED/Traceback) -> NOT running eval $(stamp)"; exit 1
fi
cd $FE
echo ">>> [1/4] manifest build+verify $(stamp)"
$PY scripts/05_add_q2_gapfill.py > logs/q2_gapfill_manifest.log 2>&1 || { echo ">>> manifest FAILED (see logs/q2_gapfill_manifest.log) $(stamp)"; exit 1; }
KEYS=$(tail -n 1 logs/q2_gapfill_manifest.log); echo ">>> $(echo $KEYS | wc -w) encoders"
echo ">>> [2/4] McMaster embed $(stamp)"
$PY scripts/20_embed.py $KEYS --tasks mcmaster > logs/q2_gapfill_mcmaster_embed.log 2>&1 || { echo ">>> McMaster embed FAILED $(stamp)"; exit 1; }
echo ">>> [3/4] Turning Chatter embed $(stamp)"
cd $TC
$PY scripts/02_embed.py $KEYS > logs/embed_q2_gapfill.log 2>&1 || { echo ">>> TC embed FAILED $(stamp)"; exit 1; }
echo ">>> [4/4] McMaster heads (same env as original shards) $(stamp)"
cd $FE
$PY scripts/30_evaluate.py $KEYS --tasks mcmaster > logs/q2_gapfill_mcmaster_eval.log 2>&1 || { echo ">>> McMaster eval FAILED $(stamp)"; exit 1; }
echo ">>> McMaster done; Turning Chatter eval (CPU, BLAS threads=1, n_jobs 16) $(stamp)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $TC
$PY -W ignore scripts/03_evaluate.py $KEYS > logs/eval_q2_gapfill.log 2>&1 || { echo ">>> TC eval FAILED $(stamp)"; exit 1; }
echo ">>> ALL DONE $(stamp)"
