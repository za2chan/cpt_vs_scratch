#!/usr/bin/env bash
# Server 1: CPT (A1) — (1) 1/8 fixed (1k..32k) -> (2) full fixed (2k..32k) -> (3) 1/8 64k ext + memo diagnostic
# Usage (on server01):
#   cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/rq2_data_scaling_probe
#   nohup bash run_server1_A1.sh > logs/server1_A1_$(hostname -s).log 2>&1 < /dev/null &
exec bash "$(dirname "$0")/run_arm_pipeline.sh" A1
