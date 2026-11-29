#!/usr/bin/env bash
# Launch MOMENT-1-Large 0.125 Scratch (A2, lr=3e-4, s0, 1k..32k)
set -euo pipefail
cd "$(dirname "$0")"
exec bash run_large_125_arm.sh A2
