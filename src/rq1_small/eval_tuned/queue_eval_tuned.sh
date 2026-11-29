#!/usr/bin/env bash
# Tuned evaluation of every checkpoint of one training seed, plus optional extra LABEL=CKPT pairs.
#   server02: nohup bash queue_eval_tuned.sh 0 A0=vanilla > logs/queue_s0.log 2>&1 < /dev/null &
#   server1 : nohup bash queue_eval_tuned.sh 1 v3_small=/mnt/workspace/jaechan_lee/project/final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_small/checkpoint_moment_joint_final.pth > logs/queue_s1.log 2>&1 < /dev/null &
#   server3 : nohup bash queue_eval_tuned.sh 2 > logs/queue_s2.log 2>&1 < /dev/null &
# Labels: <arm>_lr<lr>_s<seed>_N<steps>, R_s<seed> (A2 step-0 weights). Re-running resumes.
set -uo pipefail
cd "$(dirname "$0")"
SEED=${1:?seed}; shift
TRAIN=../train
BUDGETS=(2000 4000 8000 16000 32000 64000)
while pgrep -f "train.py --run-dir" > /dev/null; do sleep 30; done   # never share the GPU with training

items=()
for extra in "$@"; do items+=("${extra%%=*}|${extra#*=}"); done
for spec in "A1 1e-3" "A2 1e-3" "A1 1e-4"; do
  set -- $spec
  for N in "${BUDGETS[@]}"; do
    items+=("${1}_lr${2}_s${SEED}_N${N}|$TRAIN/runs/main/${1}_s${SEED}_lr${2}/models/model_N$(printf %06d $N).pth")
  done
done
items+=("R_s${SEED}|$TRAIN/runs/main/A2_s${SEED}_lr1e-3/models/model_N000000.pth")

echo "tuned eval s${SEED}: ${#items[@]} models  $(date -u +%FT%TZ)"
n=0; for it in "${items[@]}"; do
  n=$((n+1)); label=${it%%|*}; ckpt=${it#*|}
  if [ "$ckpt" != vanilla ] && [ ! -f "$ckpt" ]; then echo "tuned eval s${SEED}: [$n/${#items[@]}] MISSING $ckpt"; continue; fi
  [ "$ckpt" != vanilla ] && ckpt=$(realpath "$ckpt")
  echo "tuned eval s${SEED}: [$n/${#items[@]}] $label  $(date -u +%FT%TZ)"
  bash launch_eval.sh "$label" "$ckpt" > logs/eval_${label}.log 2>&1
  echo "tuned eval s${SEED}: [$n/${#items[@]}] $label exit $?  $(date -u +%FT%TZ)"
done
echo "tuned eval s${SEED}: all done  $(date -u +%FT%TZ)"
