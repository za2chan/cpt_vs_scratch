#!/usr/bin/env bash
# Server 1 / Server 3 dispatcher for Q2 gap-filling (M, B, MB only):
#   Phase 1 (Gap ②): Seed 0 CPT 32k/64k extension (3 runs, ~3.3h each)
#     - server1 (2 runs, ~6.6h): M, MB
#     - server3 (1 run,  ~3.3h): B
#   Phase 2 (Gap ①): Seed 1 symmetric 0->64k (6 runs, ~4.45h each)
#     - server1 (3 runs, ~13.4h): M:CPT:1, M:SCR:1, MB:CPT:1
#     - server3 (3 runs, ~13.4h): B:CPT:1, B:SCR:1, MB:SCR:1
#   Phase 3 (Gap ①): Seed 2 symmetric 0->64k (6 runs, ~4.45h each)
#     - server1 (3 runs, ~13.4h): M:CPT:2, M:SCR:2, MB:CPT:2
#     - server3 (3 runs, ~13.4h): B:CPT:2, B:SCR:2, MB:SCR:2
#
# Total (all phases): 15 runs (~63.3 GPU-h) -> server1 ~33.3h, server3 ~30.0h (~1.4 days parallel).
#
# Usage:
#   bash train/launch_q2_gapfill.sh <server1|server3> [phase1|phase2|phase3|all] [--dry-run]
#
# Recommended background launch:
#   # On server01:
#   cd /mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy
#   nohup bash train/launch_q2_gapfill.sh server1 all > logs/q2_gapfill_mbb_server01.log 2>&1 < /dev/null &
#
#   # On server03:
#   cd /mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy
#   nohup bash train/launch_q2_gapfill.sh server3 all > logs/q2_gapfill_mbb_server03.log 2>&1 < /dev/null &
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)

ROLE=${1:-}
PHASE=${2:-all}
DRY=${3:-}

if [[ "$ROLE" != "server1" && "$ROLE" != "server3" ]]; then
  echo "usage: $0 <server1|server3> [phase1|phase2|phase3|all] [--dry-run]"
  exit 2
fi
if [[ "$PHASE" != "phase1" && "$PHASE" != "phase2" && "$PHASE" != "phase3" && "$PHASE" != "all" ]]; then
  echo "bad phase '$PHASE' (expected phase1|phase2|phase3|all)"
  exit 2
fi

if [ "$ROLE" = "server1" ]; then
  P1_CORPORA=(M MB)
  P2_JOBS=(M:CPT:1 M:SCR:1 MB:CPT:1)
  P3_JOBS=(M:CPT:2 M:SCR:2 MB:CPT:2)
else
  P1_CORPORA=(B)
  P2_JOBS=(B:CPT:1 B:SCR:1 MB:SCR:1)
  P3_JOBS=(B:CPT:2 B:SCR:2 MB:SCR:2)
fi

run_cmd() {
  if [ "$DRY" = "--dry-run" ]; then
    echo "[DRY-RUN] $*"
  else
    "$@"
  fi
}

echo "=== Q2 gap-fill (M, B, MB) | role=$ROLE | phase=$PHASE | host=$(hostname) | gpu=${GPU:-0} | $(date -u +%FT%TZ) ==="

if [[ "$PHASE" == "phase1" || "$PHASE" == "all" ]]; then
  echo "=== [Phase 1] Seed 0 CPT 32k/64k extension: ${P1_CORPORA[*]} ==="
  run_cmd bash "$HERE/train/run_cpt_ext.sh" "${P1_CORPORA[@]}"
fi

if [[ "$PHASE" == "phase2" || "$PHASE" == "all" ]]; then
  echo "=== [Phase 2] Seed 1 symmetric 0->64k: ${P2_JOBS[*]} ==="
  run_cmd bash "$HERE/train/run_combo_64k.sh" "${P2_JOBS[@]}"
fi

if [[ "$PHASE" == "phase3" || "$PHASE" == "all" ]]; then
  echo "=== [Phase 3] Seed 2 symmetric 0->64k: ${P3_JOBS[*]} ==="
  run_cmd bash "$HERE/train/run_combo_64k.sh" "${P3_JOBS[@]}"
fi

echo "=== Q2 gap-fill (M, B, MB) DONE | role=$ROLE | phase=$PHASE | host=$(hostname) | $(date -u +%FT%TZ) ==="
