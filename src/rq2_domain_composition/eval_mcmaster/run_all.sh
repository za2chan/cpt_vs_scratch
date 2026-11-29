#!/bin/bash
# Re-run everything (raw data must exist at RAW). Steps are idempotent; MOMENT folds with *_done.json are skipped.
set -e
cd /mnt/workspace/jaechan_lee/project/battery_mcmaster
PY=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
RAW=/mnt/workspace/jaechan_lee/data/mcmaster_tesla2170/raw   # unzip of Borealis doi:10.5683/SP3/ZVTR4B "1-Open Data_Updated_30_06_2026.zip" (md5 b05b8bf5bb38d8df280c8a67371a1f74)
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 HF_HUB_OFFLINE=1
$PY -I 01_audit_convert.py $RAW
$PY -I 02_windows.py
$PY -I 03_baselines.py
$PY -I 03b_analog_diag.py
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY 04_moment.py moment_base_public mixed65_v3_base
$PY -I 05_aggregate.py $RAW
