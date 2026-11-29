# v3 no_max pretrain reproduction bundle

Reproduces `kamp_awesome_nomax_{small,base,large}` (MOMENT continual pretrain on KAMP + Awesome, no per-domain window cap).

- `mfm/` — code at commit `b112432` (pre-normalize loss). HEAD uses a different loss and does **not** reproduce the original.
- `run_pretrain_v3_nomax.sh` — original hyperparameters (taken from the original `train_config.json`), paths via env vars.
- `preflight.py` — builds the datasets (and the Awesome cache on first run), checks the window counts.
- `requirements.txt` — verified package versions.

## Setup
```bash
python3.10 -m venv env   # or uv venv / conda
env/bin/pip install -r requirements.txt
env/bin/pip install --no-deps momentfm==0.1.4
```
MOMENT weights come from the HF Hub (`AutonLab/MOMENT-1-{small,base,large}`). On an offline server, copy the HF cache and set `HF_HOME`.

## Run
```bash
DATA_ROOT=/path/to/MFM_data PYTHON=$PWD/env/bin/python GPU=0 \
  nohup bash run_pretrain_v3_nomax.sh > run.log 2>&1 &
# one size only:  ... bash run_pretrain_v3_nomax.sh large
```
`DATA_ROOT` must contain `kamp_dataset/` and `awesome_industrial_dataset/`. The first run builds `$DATA_ROOT/_window_cache` (~26GB; override with `CACHE_DIR`).

## Checks against the original run
Preflight (stops if any mismatch):

| | expected |
|---|---|
| KAMP files | 258 |
| KAMP train windows | 321,357 |
| Awesome train / val windows | 11,537,586 / 1,487,775 |
| steps/epoch (batch 2048) | 5,790 |

Cache hash should be `dfc81a09ba66572611b20311fd056580` (`$CACHE_DIR/cache_config.json`).

Training loss: `Step N: avg_loss=...` is the running mean since the start of the epoch. Original values, same definition:

| model | step 100 | step 200 | step 300 | final val (ep1 / ep2) | time (orig.) |
|---|---|---|---|---|---|
| small | 0.9146 | 0.7673 | 0.7104 | 0.4003 / 0.3945 | 148 min |
| base | 0.7395 | 0.6448 | 0.6074 | 0.3886 / 0.3836 | 386 min |
| large | 0.4838 | 0.4725 | 0.4661 | 0.3715 / 0.3673 | 1155 min |

Smoke test on the source server (small): step 100/200/300 = 0.9230 / 0.7717 / 0.7135 with this code (HEAD code: 3.2479 / 1.9085 / 1.3435).
The original code skips NaN/Inf steps in `step_train_losses`, so its list is ~200 entries shorter than 2 × 5,790.
