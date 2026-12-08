#!/usr/bin/env bash
source /workspace/jaechan_lee/fragile_reselect/env.sh; cd /workspace/jaechan_lee/fragile_reselect
( $PY -u /workspace/jaechan_lee_local/git/cpt_vs_scratch/src/rq1_large/early_0_2k/coal_multiseed_tune.py --task coal_fired_boiler --jobs jobs/coal_shardA.json --out-root results/coal_shardA > logs/coal_shardA.log 2>&1
  $PY -u /workspace/jaechan_lee_local/git/cpt_vs_scratch/src/rq1_large/early_0_2k/coal_multiseed_tune.py --task hydraulic_system --jobs jobs/hydraulic.json --out-root results/hydraulic > logs/hydraulic.log 2>&1 ) &
$PY -u /workspace/jaechan_lee_local/git/cpt_vs_scratch/src/rq1_large/early_0_2k/coal_multiseed_tune.py --task coal_fired_boiler --jobs jobs/coal_shardB.json --out-root results/coal_shardB > logs/coal_shardB.log 2>&1 &
wait; echo "MAIN DONE $(TZ=Asia/Seoul date '+%F %T KST')" > logs/main_done.txt
