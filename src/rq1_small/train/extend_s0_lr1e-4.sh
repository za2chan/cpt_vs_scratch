#!/usr/bin/env bash
# Seed 0 only: extend A1 1e-4 (conservative-LR CPT) from the saved 57.6k stable state to 86.4k (keeping
# the 69,030 and 86,400 stable states) and make the N=76,700 and N=96,000 models, mirroring extend_s0.sh.
# Evaluation waits for extend_s0.sh to print '>>> all done' (it deletes eval_tuned{,_ext}/cache at the
# end, which would break an eval running at the same time), then uses the same namespaces/tasks and
# deletes the caches this creates.
#   nohup bash extend_s0_lr1e-4.sh > logs/extend_s0_lr1e-4.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONHASHSEED=0
PY=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
E=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch
stamp() { date -u +%FT%TZ; }

COMMON=(--run-dir runs/main/A1_s0_lr1e-4 --arm A1 --seed 0 --peak-lr 1e-4)
echo ">>> A1 1e-4 stable 57600 -> 86400  $(stamp)"
"$PY" -u train.py "${COMMON[@]}" stable --until 86400 --keep 69030 86400 || { echo "FAILED stable"; exit 1; }
for N in 76700 96000; do
  echo ">>> A1 1e-4 decay N=$N  $(stamp)"
  "$PY" -u train.py "${COMMON[@]}" --no-prewarm decay --budget $N || { echo "FAILED decay $N"; exit 1; }
done
echo ">>> training done  $(stamp)"

echo ">>> waiting for extend_s0.sh to finish (logs/extend_s0.log)  $(stamp)"
until grep -qE '^>>> all done|^FAILED|namespace changed; stop' logs/extend_s0.log 2>/dev/null; do sleep 60; done
while pgrep -f "launch_eval.sh|run_eval_tuned.py|run_eval_ext.py" > /dev/null; do sleep 30; done
echo ">>> extend_s0.sh finished: $(grep -E '^>>> all done|^FAILED|namespace changed' logs/extend_s0.log | tail -1)  $(stamp)"

# evaluation must land in the existing namespaces (same protocol + code)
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
check_ns $E/eval_tuned fb14112cabd84c55 || { echo "eval_tuned namespace changed; stop"; exit 1; }
check_ns $E/eval_tuned_ext 458db89212175ec7 || { echo "eval_tuned_ext namespace changed; stop"; exit 1; }

for N in 76700 96000; do
  CK=$(realpath runs/main/A1_s0_lr1e-4/models/model_N$(printf %06d $N).pth); L=A1_lr1e-4_s0_N${N}
  echo ">>> eval $L (Table 7: 5 tasks)  $(stamp)"
  (cd $E/eval_tuned && bash launch_eval.sh $L $CK --tasks tep sk_chemical hydraulic_system tetouan_power coal_fired_boiler > logs/eval_${L}.log 2>&1) || echo "FAILED eval_tuned $L"
  echo ">>> eval $L (extended grid: appliances)  $(stamp)"
  (cd $E/eval_tuned_ext && bash launch_eval.sh $L $CK --tasks appliances_energy > logs/eval_${L}.log 2>&1) || echo "FAILED eval_tuned_ext $L"
done
for d in $E/eval_tuned/cache $E/eval_tuned_ext/cache; do
  [ -d "$d" ] && { echo ">>> delete $d ($(du -sh $d | cut -f1))"; rm -rf "$d"; }
done
echo ">>> all done  $(stamp)"
