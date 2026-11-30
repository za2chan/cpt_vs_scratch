#!/usr/bin/env bash
# Server 3: Scratch (A2) — (1) 1/8 fixed (1k..32k) -> (2) full fixed (2k..32k) -> (3) 1/8 64k ext + memo diagnostic
# Usage (on server03):
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/rq2_data_scaling_probe
#   nohup bash run_server3_A2.sh > logs/server3_A2_$(hostname -s).log 2>&1 < /dev/null &
exec bash "$(dirname "$0")/run_arm_pipeline.sh" A2
