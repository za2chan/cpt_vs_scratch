#!/usr/bin/env bash
# Keep feature caches while evaluation runs; once every seed's evaluation queue reports
# 'all done' (logs/queue_eval_s{0,1,2}.log, on shared storage), record which expected results
# exist and delete this study's feature caches (cache/ and smoke_cache/ in this folder only).
#   nohup bash cleanup_cache_after_eval.sh > logs/cleanup_cache.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")"
SEEDS=(0 1 2)
echo "cleanup: waiting for queue_eval 'all done' for seeds ${SEEDS[*]}  $(date -u +%FT%TZ)"
while true; do
  done_n=0
  for s in "${SEEDS[@]}"; do grep -q "all done" logs/queue_s${s}.log 2>/dev/null && done_n=$((done_n+1)); done
  [ $done_n -eq ${#SEEDS[@]} ] && break
  sleep 120
done
sleep 60   # let the last result files land
echo "cleanup: all evaluation queues done  $(date -u +%FT%TZ)"

# completeness record: labels x head seeds x subtasks
/mnt/workspace/jaechan_lee/project/nomax_env/bin/python - <<'EOF'
import json
from pathlib import Path
root = Path('results')
proto = json.loads(Path('protocol.json').read_text())
ns = sorted(p for p in root.iterdir() if p.is_dir() and any(
    json.loads(m.read_text())['identity']['protocol'] == proto for m in p.glob('*/model.json')))   # this protocol only
subtasks = ['samyang', 'appliances_energy', 'tetouan_power_zone1', 'tetouan_power_zone2', 'tetouan_power_zone3',
            'coal_fired_boiler', 'tep', 'sk_chemical', 'turning_chatter', 'hydraulic_system']
labels = ['A0', 'v3_small'] + [f'{a}_lr{lr}_s{s}_N{n}' for s in (0, 1, 2) for a, lr in (('A1', '1e-3'), ('A2', '1e-3'), ('A1', '1e-4'))
                               for n in (2000, 4000, 8000, 16000, 32000, 64000)] + [f'R_s{s}' for s in (0, 1, 2)]
for n in ns:
    missing = [f'{l}/seed_{h}/{t}' for l in labels for h in (42, 43, 44) for t in subtasks
               if not (n/l/f'seed_{h}'/t/'results.json').exists()]
    total = len(labels) * 3 * len(subtasks)
    print(f'cleanup: namespace {n.name}: {total - len(missing)}/{total} results present')
    for m in missing[:30]:
        print(f'cleanup:   missing {m}')
    (n/'completeness_before_cache_delete.json').write_text(json.dumps({'labels': labels, 'missing': missing}, indent=1))
EOF

for d in cache smoke_cache; do
  if [ -d "$d" ]; then
    size=$(du -sh "$d" 2>/dev/null | cut -f1)
    rm -rf "$d"
    echo "cleanup: deleted $d ($size)  $(date -u +%FT%TZ)"
  fi
done
echo "cleanup: done  $(date -u +%FT%TZ)"
