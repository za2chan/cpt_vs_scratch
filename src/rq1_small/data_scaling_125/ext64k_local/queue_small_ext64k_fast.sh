#!/usr/bin/env bash
# Small 0.125 64k extension with FAST training: 6 trainings run back-to-back on the GPU; each finished run's
# eval (eval_125.py + TC Q2) runs in the background while the next one trains. HF upload (flock-serialized)
# after each training. Also evaluates the two FAST-verify N32000 checkpoints for the 7-task equivalence check.
set -uo pipefail
S=/workspace/jaechan_lee_local/scripts
LDS=/workspace/jaechan_lee_local/data_scaling_125
Q=$LDS/logs/queue_small.log; SL=$LDS/logs
H=$(hostname | cut -d- -f1)
kst() { TZ=Asia/Seoul date '+%F %T KST'; }
upload() {
  flock /workspace/jaechan_lee_local/hf/.upload.lock env HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface \
  HF_HUB_CACHE=/workspace/jaechan_lee_local/hf/cache HF_XET_CACHE=/workspace/jaechan_lee_local/hf/xet PYTHONDONTWRITEBYTECODE=1 \
  /mnt/workspace/jaechan_lee/project/nomax_env/bin/python -I $S/hf_upload_incremental.py --execute \
    >> /workspace/jaechan_lee_local/hf/upload_small.log 2>&1
  RC=$?; echo "[$(kst)] hf upload rc=${RC}" >> "$Q"
}
verify_eval() {
  V=$LDS/verify_fast
  for r in A1 A2; do
    /mnt/workspace/jaechan_lee/project/cu128_env/bin/python -u /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125/eval_125.py \
      --run-dir $V/f0.125_${r}_s0 --label-prefix fastverify_f0.125_${r}_s0 --budgets 32000 \
      --out-dir $V/results --local-cache /workspace/jaechan_lee_local/tmp/small_eval_fastverify_${r} >> $V/eval_${r}.log 2>&1
    echo "[$(kst)] END   fastverify eval ${r} rc=$?" >> "$Q"
  done
}
echo "[$(kst)] QUEUE (FAST) START" >> "$Q"
( export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface; verify_eval ) &
EVALS=($!)
for SEED in 0 1 2; do
  for ARM in A1 A2; do
    echo "[$(kst)] START train ${ARM} s${SEED}" >> "$Q"
    bash $S/run_small_125_ext64k_local.sh $ARM $SEED train > "$SL/small_ext64k_${ARM}_s${SEED}_train_${H}.log" 2>&1 < /dev/null
    RC=$?; echo "[$(kst)] END   train ${ARM} s${SEED} rc=${RC}" >> "$Q"
    [[ $RC -eq 0 ]] || continue
    ( bash $S/run_small_125_ext64k_local.sh $ARM $SEED eval > "$SL/small_ext64k_${ARM}_s${SEED}_eval_${H}.log" 2>&1 < /dev/null
      echo "[$(kst)] END   eval ${ARM} s${SEED} rc=$?" >> "$Q" ) &
    EVALS+=($!)
    upload &
  done
done
wait
upload
echo "[$(kst)] QUEUE DONE" >> "$Q"
