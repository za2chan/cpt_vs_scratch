#!/bin/bash
source /workspace/jaechan_lee/env.sh
ts() { TZ=Asia/Seoul date '+%F %T KST'; }
OUT=$LW/results/rq1_large/early_0_2k
train() {  # $1 = seed
  local RD=$LW/runs/large_cpt_lr3e-4_early_0_2k_s$1
  echo "[$(ts)] TRAIN s$1 start"
  $PY -u $L/train_large_early_0_2k.py --run-dir $RD --seed $1 --peak-lr 3e-4 --micro-batch-size 256 --no-prewarm > $LW/logs/train_early_0_2k_s$1.log 2>&1
  echo "[$(ts)] TRAIN s$1 exit=$?"
}
post() {  # $1 = seed : 6-task eval -> coal multiseed -> repr
  local RD=$LW/runs/large_cpt_lr3e-4_early_0_2k_s$1
  local M=$RD/models
  echo "[$(ts)] EVAL s$1 start"
  (cd $L && $PY -u $L/eval_large_early_0_2k.py --run-dir $RD --seed $1 --lr 3e-4 --out-dir $OUT --mirror-dir $OUT > $LW/logs/eval_early_0_2k_s$1.log 2>&1)
  echo "[$(ts)] EVAL s$1 exit=$?"
  python3 - <<PYEOF
import json
steps=[0,50,100,200,400,600,800,1000,1500,2000]
jobs=[{'label':f'large_cpt_lr3e-4_early_0_2k_s$1_step{s}','checkpoint':f'$M/model_step{s:06d}.pth','size':'large'} for s in steps]
jobs.append({'label':'large_cpt_lr3e-4_early_0_2k_s$1_N2000_decayed','checkpoint':'$M/model_N002000_decayed.pth','size':'large'})
json.dump(jobs,open('$LW/scripts/coal_jobs_s$1.json','w'),indent=1)
PYEOF
  echo "[$(ts)] COAL s$1 start"
  (cd $LW && $PY -u $LW/scripts/coal_multiseed_tune.py --jobs $LW/scripts/coal_jobs_s$1.json --out-root $LW/results/coal_multiseed_s$1 > $LW/logs/coal_multiseed_s$1.log 2>&1)
  echo "[$(ts)] COAL s$1 exit=$?"
  echo "[$(ts)] REPR s$1 start"
  (cd $L && $PY -u $L/analyze_large_early_0_2k_repr.py --run-dir $RD --seed $1 --out-dir $OUT --mirror-dir $OUT > $LW/logs/repr_early_0_2k_s$1.log 2>&1)
  echo "[$(ts)] REPR s$1 exit=$?"
}
while [ -d /proc/1261878 ]; do sleep 60; done
echo "[$(ts)] s0 repr finished"
train 1
post 1 &
P1=$!
train 2
post 2 &
P2=$!
wait $P1 $P2
echo "[$(ts)] PIPELINE DONE"
