#!/bin/bash
# MFM Continual Pretrain — final corpus v2 (loader v5: one loader and one rule set for Awesome, post_awesome and KAMP), no_max — small → base → large
#
# Code   : mfm/ = commit b112432 (pre-normalize loss; the code the original
#          kamp_awesome_nomax_* checkpoints were trained with, 2026-03-26~27)
# Args   : identical to the original train_config.json
#
# Usage:
#   DATA_ROOT=/path/to/MFM_data PYTHON=/path/to/python GPU=0 bash run_pretrain_final.sh [small base large]
#
# Env vars (defaults in brackets):
#   DATA_ROOT  dir containing kamp_dataset/ and awesome_industrial_dataset/  [required]
#   CACHE_DIR  shared Awesome window-cache root; each config gets its own subfolder
#              [$DATA_ROOT/_cache/awesome_windows]  (see $DATA_ROOT/_cache/README.md)
#   SAVE_ROOT  checkpoint output root  [<bundle>/checkpoints]
#   PYTHON     python interpreter  [python]
#   GPU        CUDA_VISIBLE_DEVICES  [0]
#   HF_HOME    HuggingFace cache (MOMENT weights)  [unchanged]
#   SKIP_PREFLIGHT=1  skip the window-count check
#   EXTRA_AWESOME_DIRS  extra domain roots read by the same loader  ["$DATA_ROOT/post_awesome_dataset $DATA_ROOT/kamp_dataset"]
#   RUN_TAG    checkpoint name tag → kamp_awesome_${RUN_TAG}_nomax_<size>  [final_v3]
#   PREFLIGHT_ONLY=1  build the cache + run preflight, then exit without training

set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${DATA_ROOT:?set DATA_ROOT to the dir containing kamp_dataset/ and awesome_industrial_dataset/}"
CACHE_DIR="${CACHE_DIR:-$DATA_ROOT/_cache/awesome_windows}"
SAVE_ROOT="${SAVE_ROOT:-$BUNDLE_DIR/checkpoints}"
PYTHON="${PYTHON:-python}"
RUN_TAG="${RUN_TAG:-final_v3}"
read -r -a EXTRA_DIRS <<< "${EXTRA_AWESOME_DIRS:-$DATA_ROOT/post_awesome_dataset $DATA_ROOT/kamp_dataset}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$BUNDLE_DIR"

if [ $# -gt 0 ]; then SIZES=("$@"); else SIZES=(small base large); fi

LOG_DIR="$SAVE_ROOT/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
cd "$BUNDLE_DIR"

COMMON_ARGS=(
    --data_source awesome    # KAMP is read by the Awesome loader as an extra root (same rules for every source)
    --awesome_data_dir "$DATA_ROOT/awesome_industrial_dataset"
    --cache_dir "$CACHE_DIR"
    --max_windows_per_domain -1
    --seq_len 512 --stride 512
    --min_rows 512
    --awesome_min_rows 512   # every segment / NaN-free piece: >= seq_len rows (MOMENT: length >= seq_len)
    --epochs 2
    --batch_size 2048
    --accumulation_steps 1
    --optimizer adamw
    --lr 1e-5
    --weight_decay 0.01
    --gradient_clip 1.0
    --lr_schedule cosine
    --warmup_ratio 0.02
    --eta_min_ratio 0.3
    --mask_ratio 0.3
    --use_amp --amp_dtype bf16
    --val_split 0.02         # held-out tail per series for the learning curve only (original v3: 0.1)
    --num_workers 4
    --log_interval 100
    --seed 42
)
if [ ${#EXTRA_DIRS[@]} -gt 0 ]; then COMMON_ARGS+=(--extra_awesome_dirs "${EXTRA_DIRS[@]}"); fi

echo "=============================================="
echo " final-corpus retrain, no_max  (code: $(cat "$BUNDLE_DIR/CODE_COMMIT") + final-corpus loader changes)"
echo "  DATA_ROOT : $DATA_ROOT"
echo "  CACHE_DIR : $CACHE_DIR"
echo "  SAVE_ROOT : $SAVE_ROOT"
echo "  PYTHON    : $PYTHON"
echo "  GPU       : $CUDA_VISIBLE_DEVICES"
echo "  extra dirs: ${EXTRA_DIRS[*]:-none}"
echo "  run tag   : $RUN_TAG"
echo "  sizes     : ${SIZES[*]}"
echo "  logs      : $LOG_DIR"
echo "=============================================="

# ── Preflight: build datasets (+ Awesome cache on first run), check window counts ──
if [ "${SKIP_PREFLIGHT:-0}" != "1" ]; then
    echo ""
    echo ">>> Preflight (dataset build + KAMP/domain-set check)  $(date)"
    "$PYTHON" preflight.py "${COMMON_ARGS[@]}" 2>&1 | tee "$LOG_DIR/preflight.log"
fi

if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then
    echo "PREFLIGHT_ONLY=1 — stopping before training.  $(date)"
    exit 0
fi

for SIZE in "${SIZES[@]}"; do
    MODEL="AutonLab/MOMENT-1-$SIZE"
    SAVE_DIR="$SAVE_ROOT/kamp_awesome_${RUN_TAG}_nomax_$SIZE"

    echo ""
    echo "=============================================="
    echo " Continual Pretrain (final corpus, no_max): $MODEL"
    echo " Save dir: $SAVE_DIR"
    echo " Started at: $(date)"
    echo "=============================================="

    "$PYTHON" mfm/pretrain_moment.py \
        --model_name "$MODEL" \
        --save_dir "$SAVE_DIR" \
        "${COMMON_ARGS[@]}" \
        2>&1 | tee "$LOG_DIR/${SIZE}_train.log"

    echo ">>> [$SIZE] Finished at: $(date)"
done

echo ""
echo "All done: ${SIZES[*]}  $(date)"
