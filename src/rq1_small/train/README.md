# CPT vs scratch — training (MOMENT-small)

A1 = public MOMENT-1-small (HF rev `411e288`) continued on the manufacturing corpus (CPT).
A2 = the same config randomly initialized (scratch). Both train on the final_retrain_v3 window cache
(`/mnt/data/MFM_data/_cache/awesome_windows/awesome_seq512_stride512_da376abb7a1b`, read-only;
train 12,063,332 / val 750,923 windows, 115,885 train windows left-padded to 512 with 500 observed).
final_retrain_v3 code is not modified.

## Fixed settings (proposal v3 §6.2)

| | |
|---|---|
| objective | same as v3 `joint_pretrain`: per-window mean/std over observed points, 30% patch masking among fully observed patches (19/64, or 18/62 when padded), MSE on masked observed points, MOMENT-internal RevIN; checked equal by `verify.py loss-equiv` |
| optimizer | AdamW β=(0.9, 0.999), weight decay 0.01 (none on biases / LayerNorm weights, as v3), clip max-norm 1.0, batch 2048, bf16 autocast, gradient checkpointing off |
| schedule | `schedule.py`: warmup 500 (linear), constant peak; budget N model = stable state at 0.9N + 0.1N cosine-decay steps to 0.1 × peak. The stable LR takes no budget argument. |
| windows / order | fixed 512/512 windows; epoch e = permutation `SeedSequence([seed, 1, e])` of all train windows, no replacement, drop_last (5,890 steps/epoch); step k's masks from `SeedSequence([seed, 2, k])`. Same seed ⇒ A1 and A2 see identical batches and masks. |
| RNG separation | order and masks are numpy streams keyed by (seed, epoch/step); A2 init uses torch seed `SeedSequence([seed, 11])`, dropout `SeedSequence([seed, 12])`; DataLoaders draw their worker base seed from a private generator so creating a loader never shifts dropout |
| A2 init | momentfm constructor: HF T5 init, orthogonal (gain 1.41) patch embedding and head, zero mask embedding. The fixed sinusoidal position buffer is copied from the public checkpoint (it differs from a fresh computation by up to 2.4e-4). |
| validation | all 750,923 val windows, cache order, masks from a fixed seed shared by every run; global masked MSE. A fixed 32,768-window subset is logged every 1,000 steps. |

## Run layout (`runs/<group>/<arm>_s<seed>[...]`)

- `run.json` — identity (arm, seed, peak LR, optimizer/schedule constants, cache identity, HF revision); a run refuses to resume with different settings or changed code (`--allow-code-change` to override)
- `states/step_NNNNNN.pt` — full resume state: model, optimizer, torch CPU/CUDA RNG, step (the data position is the step)
- `states/latest_<phase>.pt` — crash-recovery state every 1,000 steps, removed when the phase ends
- `models/model_NNNNNN.pth` — evaluation checkpoints (`model_state_dict`); `model_000000.pth` is the step-0 model (A2's is the random-init reference R)
- `logs/steps_<phase>.jsonl` — per step: lr, loss, pre-clip grad norm, clipped, window-ID hash, mask hash, seconds
- `logs/val_full.jsonl`, `logs/timing_*.json`

## Commands

```bash
cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train
PY=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
$PY -m unittest -v test_train.py
$PY verify.py wsd | init | loss-equiv | leakage
$PY verify.py resume --device cuda --batch-size 2048 --steps 40
$PY verify.py compare-logs runs/main/A1_s0 runs/main/A2_s0                 # same seed: identical
$PY verify.py compare-logs runs/main/A1_s0 runs/main/A1_s1 --expect different
$PY verify.py eval-compat runs/main/A2_s0/models/model_N000000.pth

bash run_pilot.sh A1 0 5e-6 1e-5 3e-5          # LR pilot (budget 11,780)
bash run_pilot.sh A2 0 5e-5 1e-4 3e-4
bash run_main.sh  A1 0 <peak LR>                 # stable to 57,600 + budgets 2k..64k
```

Every command resumes when re-run. `GPU=1 bash ...` selects a GPU. Each process first reads the
cache files once sequentially (`--no-prewarm` to skip): cold random reads from NFS made the
first steps about 3x slower.
