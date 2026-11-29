#!/usr/bin/env bash
# Wait for CPT 3e-4 s0 stage-2 fast (32k->64k + eval) to finish, then 2k/4k/8k/16k decay + eval, then replot.
cd "$(dirname "$0")"
kst() { TZ=Asia/Seoul date '+%F %T KST'; }
echo "[$(kst)] waiting for run_cpt3e-4_s0_stage2_fast.sh"
while pgrep -f "bash run_cpt3e-4_s0_stage2_fast.sh" >/dev/null; do sleep 60; done
echo "[$(kst)] stage2 fast exited"; tail -2 logs/large_cpt_lr3e-4_s0_stage2_fast_server02.log
bash run_large_cpt3e-4_early_2k_16k.sh && echo "[$(kst)] early 2k-16k done" || echo "[$(kst)] early 2k-16k FAILED"
/mnt/workspace/jaechan_lee/project/cu128_env/bin/python plot_large_cpt_lr_vs_scratch.py 2>&1 | tail -9
