#!/usr/bin/env bash
# Sequential queue for MOMENT-1-Large seed=2 (64k):
#   1) Large Scratch s2 (lr=3e-4, 32k + 64k eval, all 6 branch states kept)
#   2) Large CPT     s2 (lr=1e-5, 32k + 64k eval, all 6 branch states kept)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

HOST_SHORT=$(hostname | cut -d- -f1)
kst() { TZ=Asia/Seoul date '+%F %T KST'; }

echo ">>> [QUEUE s2] START host=$(hostname) gpu=${GPU:-0} at $(kst)"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

SCR_LOG="logs/large_scratch_lr3e-4_s2_${HOST_SHORT}.log"
echo ">>> [QUEUE s2] [1/2] Launching Large Scratch s2 (lr=3e-4) -> ${SCR_LOG} at $(kst)"
bash run_large_scratch_64k.sh 3e-4 2 > "${SCR_LOG}" 2>&1
echo ">>> [QUEUE s2] [1/2] DONE Large Scratch s2 at $(kst)"

CPT_LOG="logs/large_cpt_lr1e-5_s2_${HOST_SHORT}.log"
echo ">>> [QUEUE s2] [2/2] Launching Large CPT s2 (lr=1e-5) -> ${CPT_LOG} at $(kst)"
SEED=2 PEAK_LR=1e-5 bash run_large_cpt_64k.sh > "${CPT_LOG}" 2>&1
echo ">>> [QUEUE s2] [2/2] DONE Large CPT s2 at $(kst)"

echo ">>> [QUEUE s2] ALL DONE at $(kst)"
