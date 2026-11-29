#!/usr/bin/env bash
# Seed 0 only: extend runs from the saved 86.4k stable state to 115.2k (= 0.9 x 128k, kept as a full
# resume state), make the N=128,000 model, and evaluate with the exact evaluation code/namespaces used so far:
#   eval_tuned     (Table 7 grid)        : tep sk_chemical hydraulic_system tetouan_power coal_fired_boiler
#   eval_tuned_ext (extended LR grid)    : appliances_energy
# Jobs run in the order given:  train:<ARM>:<LR>   eval:<ARM>:<LR>
# An eval job waits until that run's N=128,000 model is finished (it may be trained on the other server).
# Feature caches are NOT deleted here (both servers share them); delete them once all evals are done.
#   server2: nohup bash extend_s0_128k.sh train:A1:1e-3 train:A1:1e-4 eval:A1:1e-4 > logs/extend_s0_128k_server2.log 2>&1 < /dev/null &
#   server1: nohup bash extend_s0_128k.sh train:A2:1e-3 eval:A2:1e-3 eval:A1:1e-3 > logs/extend_s0_128k_server1.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
E=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch
N=128000; BRANCH=115200
stamp() { date -u +%FT%TZ; }
[ $# -gt 0 ] || { echo "usage: $0 train:A1:1e-3 ... eval:A2:1e-3 ..."; exit 2; }
echo ">>> host $(hostname)  jobs: $*  $(stamp)"

check_ns() {  # dir expected
  "$PY" - "$1" "$2" <<'PY'
import sys, json, importlib.metadata as md
from pathlib import Path
d, want = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(d))
mod = __import__('run_eval_tuned' if (d/'run_eval_tuned.py').exists() else 'run_eval_ext')
p = json.loads((d/'protocol.json').read_text())
env = {n: md.version(n) for n in ['torch', 'momentfm', 'transformers', 'numpy', 'pandas', 'scikit-learn']}
ns = mod.digest({'protocol': p, 'code_sha256': mod.code_sha(), 'packages': env, 'smoke': False})[:16]
print(d.name, ns, 'OK' if ns == want else 'MISMATCH'); sys.exit(0 if ns == want else 1)
PY
}

for JOB in "$@"; do
  IFS=: read -r KIND ARM LR <<< "$JOB"
  RUN=runs/main/${ARM}_s0_lr${LR}
  [ -f $RUN/run.json ] || { echo "FAILED no run $RUN"; exit 1; }
  MODEL=$RUN/models/model_N$(printf %06d $N).pth
  DONE=$RUN/logs/timing_decay_N$(printf %06d $N).json   # written after the model is saved
  case $KIND in
    train)
      COMMON=(--run-dir $RUN --arm $ARM --seed 0 --peak-lr $LR)
      echo ">>> $ARM $LR stable -> $BRANCH  $(stamp)"
      "$PY" -u train.py "${COMMON[@]}" stable --until $BRANCH --keep $BRANCH || { echo "FAILED $ARM $LR stable"; exit 1; }
      echo ">>> $ARM $LR decay N=$N  $(stamp)"
      "$PY" -u train.py "${COMMON[@]}" --no-prewarm decay --budget $N || { echo "FAILED $ARM $LR decay"; exit 1; }
      echo ">>> $ARM $LR training done  $(stamp)" ;;
    eval)
      echo ">>> waiting for $MODEL  $(stamp)"
      until [ -f "$MODEL" ] && [ -f "$DONE" ]; do sleep 60; done
      check_ns $E/eval_tuned fb14112cabd84c55 || { echo "eval_tuned namespace changed; stop"; exit 1; }
      check_ns $E/eval_tuned_ext 458db89212175ec7 || { echo "eval_tuned_ext namespace changed; stop"; exit 1; }
      CK=$(realpath $MODEL); L=${ARM}_lr${LR}_s0_N${N}
      echo ">>> eval $L (Table 7: 5 tasks)  $(stamp)"
      (cd $E/eval_tuned && bash launch_eval.sh $L $CK --tasks tep sk_chemical hydraulic_system tetouan_power coal_fired_boiler > logs/eval_${L}.log 2>&1) || echo "FAILED eval_tuned $L"
      echo ">>> eval $L (extended grid: appliances)  $(stamp)"
      (cd $E/eval_tuned_ext && bash launch_eval.sh $L $CK --tasks appliances_energy > logs/eval_${L}.log 2>&1) || echo "FAILED eval_tuned_ext $L" ;;
    *) echo "FAILED unknown job $JOB"; exit 1 ;;
  esac
done
echo ">>> all done  $(stamp)"
