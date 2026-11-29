# Manufacturing adaptation strategy — R+M+B 4k LR pilot (2026-11-11)

Compares peak LRs for CPT (public MOMENT-1-small) vs Scratch on the rotating-machinery (R) + machining (M) + battery (B) mixed corpus.
This run covers training, validation, and reporting of the 4k pilot only.

## Inputs

- **v2 manifest**: `/mnt/workspace/jaechan_lee/project/pretrain_domain_split/outputs/manifest/{R,M,B}_{train,val}.parquet`
  (verification.json: R/M/B pass. `manifest_v1_20261111/` is the previous version and is not used)
- **Training code**: unchanged `cpt_vs_scratch/train/train.py` (`data.py`, `schedule.py`).
  - Only the cache passed via `--cache` is new.
  - The WSD schedule, A1/A2 initialization, resume states, fixed val masks, and grad-norm/clip logs are reused as is.
- **Python**: `project/cu128_env` (server02 driver is CUDA 12.8, so nomax_env's torch cu130 cannot initialize CUDA).

## Pipeline

```bash
cd /mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy
PY="env PYTHONDONTWRITEBYTECODE=1 /mnt/workspace/jaechan_lee/project/nomax_env/bin/python -B"
for k in IMS XJTU PHM09 BOSCH NASAMILL CNCMILL HIRF PAN18650 NASABATT KAMP9; do
  $PY scripts/01_extract_windows.py $k > logs/01_$k.log 2>&1 &   # unchanged v3 loader, val_split=0, keep only manifest windows + hash match
done; wait
$PY scripts/02_build_cache.py      # cache/rmb_v2_seq512: train R,M,B order 3,000,000 / val 66,651, re-hash after writing
$PY scripts/03_verify_loader.py    # counts, disjointness, 2,048 per step, first batches, per-field cumulative counts -> results/loader_check.json
nohup bash train/run_pilot4k.sh CPT:3e-4 CPT:1e-3 SCR:3e-4 SCR:1e-3 > logs/pilot4k.log 2>&1 < /dev/null &
/mnt/workspace/jaechan_lee/project/cu128_env/bin/python scripts/05_pilot_report.py   # results/pilot4k_{summary.json,table.md}
```

`run_pilot4k.sh` does the following for each run:
1. `train.py stable --until 3600 --keep 900 1800 3600`
2. `train.py decay --budget 4000`
3. `scripts/04_eval_val.py` (per-field and per-dataset val loss)

Re-running resumes; completed decay models are skipped.

## Settings

| Item | Value |
|---|---|
| Data | R/M/B train 1,000,000 each, total 3,000,000. Each epoch uses a non-replacement permutation `SeedSequence([0,1,e])` (1,464 steps/epoch, last 1,728 windows dropped). 4,000 steps ≈ 2.73 epochs. Field shares are equal by count. |
| val | R 25,800 / M 19,966 / B 20,885, only the windows listed in the v2 val manifest. The v3 per-channel 2% split is not applied. |
| Batch | 2,048 windows per optimizer step, 1 GPU, no gradient accumulation |
| Optimization | AdamW (0.9, 0.999), wd 0.01 (bias/LayerNorm excluded), clip 1.0, bf16, masked reconstruction MSE (30% patches) |
| WSD | warmup 500 → peak held through 3,600 → 400 cosine steps down to 0.1×peak |
| LR selection | Full val of `model_N004000.pth`, with masks fixed by `VAL_SEED`. Primary metric: `(loss_R+loss_M+loss_B)/3`. Downstream scores are not used. |

## Output paths

`runs/pilot4k/{CPT,SCR}_s0_lr{3e-4,1e-3}/`:
- Resume states:
  - `states/step_000900.pt`, `step_001800.pt`
  - `states/step_003600.pt`: state before the branch, used to start the 8k/16k extensions
- 4k model: `models/model_N004000.pth`
- Initial model: `models/model_N000000.pth`
- Logs: `logs/steps_stable.jsonl`, `logs/steps_decay_N004000.jsonl`, `logs/val_full.jsonl`, `logs/val_rmb_model_N004000.json`

Extending to 8k: `train.py ... stable --until 7200 --keep 7200` (resumes from 3,600), then `decay --budget 8000`.

`runs/pilot4k_attempt1_driver_fail/` holds the empty run.json files from the first attempt that failed on CUDA initialization with nomax_env (no training happened).

## Results (completed 2026-11-11 22:59 UTC = 2026-11-12 07:59 KST)

`results/pilot4k_table.md`, `results/pilot4k_summary.json` (per-dataset loss, grad-norm statistics, cross-run checks)

| Init | Peak LR | R | M | B | Mean of 3 | Post-warmup clip rate | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| CPT | 3e-4 | 0.42754 | 0.28114 | 0.47940 | 0.39603 | 0.00% | done |
| CPT | 1e-3 | 0.41297 | 0.26716 | 0.47594 | **0.38536** | 0.00% | done |
| Scratch | 3e-4 | 0.46197 | 0.30658 | 0.48776 | 0.41877 | 0.06% | done |
| Scratch | 1e-3 | 0.44023 | 0.28802 | 0.48299 | **0.40375** | 0.09% | done |

- Both arms are lower at 1e-3 in all of R, M and B. Most of the gap comes from R and M; the gap in B is small.
- All 4 runs have identical window/mask hashes for all 4,000 steps. The two LRs within an arm have identical step-0 weights.
- The SCR runs show about 0.47 s/step because they shared the GPU with another process (02_embed.py). Results are unaffected.

## Main runs, seed 0 (7 corpus combinations × CPT/Scratch, started 2026-11-11)

- **Caches**
  - Built with `scripts/06_build_combo_caches.py`, which creates `cache/{R,M,B,RM,RB,MB}_v2_seq512`.
  - Train is a subset of the R+M+B cache rows (1,000,000 windows per field). Val is a byte copy of the R+M+B val, so every model is scored on the same windows with the same masks.
  - Summary in `results/combo_caches.json`.
- **Run script**: `train/run_combo.sh <corpus>:<CPT|SCR> ...` (LR `1e-3`)
  - Stable runs to 14,400; resume states are kept at 900/1,800/3,600/7,200/14,400.
  - Then come the N=1k/2k/4k/8k/16k decay models and per-field val for each.
  - New conditions take 17,500 steps. RMB continues the pilot run from 3,600 (13,500 steps). `runs/main/RMB_*` is a symlink.
- **Steps per epoch**
  - Single-field corpora: 488 (16k ≈ 32.8 epochs)
  - Two-field corpora: 976 (16k ≈ 16.4 epochs)
  - RMB: 1,464 (16k ≈ 10.9 epochs)

| Group | Jobs | Command (from the project directory, one GPU per server) |
|---|---|---|
| ① | R, M+B, RMB-CPT continuation | `nohup bash train/run_combo.sh R:CPT R:SCR MB:CPT MB:SCR RMB:CPT > logs/main_H1_$(hostname \| cut -d- -f1).log 2>&1 < /dev/null &` |
| ② | M, R+B, RMB-SCR continuation | `nohup bash train/run_combo.sh M:CPT M:SCR RB:CPT RB:SCR RMB:SCR > logs/main_H2_$(hostname \| cut -d- -f1).log 2>&1 < /dev/null &` |
| ③ | B, R+M (server02, started) | `nohup bash train/run_combo.sh B:CPT B:SCR RM:CPT RM:SCR > logs/main_H3_$(hostname \| cut -d- -f1).log 2>&1 < /dev/null &` |
