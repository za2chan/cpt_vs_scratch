# Small 0.125 — 64k extension (2026-12-08/09, server01 local storage)

- Runs: f0.125_{A1,A2}_s{0,1,2}, resumed from the original `states/step_028800.pt` (train_125.py, 1k–32k),
  stable 28,800 → 57,600, decay N=64000. Eval: `eval_125.py` (5 Table-7 tasks, 3 head seeds) + McMaster +
  Turning Chatter Q2 (`eval_tc_q2_cpu.py`), unchanged code.
- **Training code for 28,800 → 64,000 is the FAST wrapper** `src/rq1_small/data_scaling_125/ext64k_local/train_125_fast.py`
  (train_125.py code paths; only kernels swapped: FastT5 patch, torch.compile, fused AdamW). 1k–32k checkpoints
  are from the original train_125.py. Each run's `run.json` has a `code_changes` record. Not bit-identical.
  Speed: 0.212 → 0.073 s/step (alone).
- Equivalence check (`verify_fast_small.sh`): re-train decay N32000 from the same step_028800 with the FAST code
  and compare to the original N32000 (data order / mask hashes identical for all 786 compared steps):

| | val loss orig | val loss FAST | orig seed 0–2 range |
|---|---|---|---|
| A1 s0 | 0.226239 | 0.226035 | 0.22605–0.22641 |
| A2 s0 | 0.227803 | 0.228011 | 0.22780–0.22854 |

| task (N32000, s0) | A1 orig | A1 FAST | A1 orig s0–2 range | A2 orig | A2 FAST | A2 orig s0–2 range |
|---|---|---|---|---|---|---|
| coal MSE ↓ | 0.4077 | **0.4174** | 0.4077–0.4093 | 0.3942 | 0.3977 | 0.3942–0.4009 |
| hydraulic F1 ↑ | 0.9864 | 0.9853 | 0.9854–0.9864 | 0.9864 | 0.9862 | 0.9853–0.9864 |
| samyang MSE ↓ | 0.8810 | 0.8658 | 0.8343–0.8810 | 0.8856 | 0.8916 | 0.8752–0.9076 |
| sk_chemical F1 ↑ | 0.4409 | 0.4439 | 0.4310–0.4471 | 0.4331 | 0.4336 | 0.4247–0.4331 |
| tep F1 ↑ | 0.9960 | 0.9984 | 0.9960–0.9989 | 0.9960 | **0.9940** | 0.9952–0.9993 |
| McMaster MAE ↓ | 3.698 | 3.725 | | 3.681 | 3.622 | |

  8/10 Table-7 cells fall inside the original 3-seed range; A1 coal (+2.4% MSE) and A2 tep (−0.12%p F1) fall outside.
- 64k full val loss: A1 s0/s1/s2 0.22432/0.22441/0.22411, A2 s0/s1/s2 0.22515/0.22587/0.22531 (32k: A1 0.2262/0.2264/0.2261, A2 0.2278/0.2285/0.2280).
- Weights: HF `postech-lst/mfg-tsfm-checkpoints` `small_data_scaling_125/f0.125_{A1,A2}_s{0,1,2}/model_N064000.pth` (+ manifest rows).
- `summary_0125_per_task.csv`, `summary_0125_pooled_z.csv`, `val_loss_0125.csv`, `REPORT.md` are still the 1k–32k versions.
