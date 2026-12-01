# Analysis Agent Master Manifest (`ANALYSIS_MANIFEST.md`)

Last refreshed: **2026-12-01 22:20 KST**  
Purpose: Single-entry handoff document for downstream analysis / paper-writing agents (e.g., Claude). Read this file and [`protocols/DOWNSTREAM_EVAL_PROTOCOL.md`](./protocols/DOWNSTREAM_EVAL_PROTOCOL.md) first before touching any CSV/JSON.

> **Tip for LLM context upload**: Lightweight vector PDFs (~1.1 MiB total) live directly inside `results/*/figures/` and `results/forgetting/`. High-resolution raster PNGs (~12 MiB) are isolated in root [`figures_png/`](./figures_png/) so you can exclude `figures_png/` when attaching this repo to an LLM context window.

---

## 1. Canonical 7-Task Benchmark & Metric Directions

All 7 pure manufacturing downstream tasks use **100% Frozen Encoder + L2-Regularized Linear Probe**:

| Task Key | Display Name | Domain | Type | Primary Metric | Better | Eval Protocol |
|---|---|---|---|---|:---:|---|
| `tep` | TEP | Chemical | 18-cls | `macro_f1` | ↑ | Table 7 PyTorch Linear Probe |
| `sk_chemical` | SK Chemical | Chemical | 7-cls | `macro_f1` | ↑ | Table 7 PyTorch Linear Probe |
| `hydraulic_system` | Hydraulic System | Hydraulic | 3-cls | `macro_f1` | ↑ | Table 7 PyTorch Linear Probe |
| `samyang` | Samyang | Process Flow | Forecast (`512→6`) | `mse` | ↓ | Table 7 PyTorch Linear Probe |
| `coal_fired_boiler` | Coal-Fired Boiler | Power/Boiler | Forecast (`512→180`) | `mse` | ↓ | Table 7 PyTorch Linear Probe |
| `turning_chatter` | Turning Chatter | Machining | 3-cls (`s/i/c`) | `chunk_fw` | ↑ | Q2 10×5-fold Nested Group CV (L2 LogReg) |
| `mcmaster` | McMaster Battery | EV Battery | SOC Reg (`0–100%`) | `cell_macro_mae` | ↓ | 3-fold LOCO Closed-form SVD Ridge (`[v_last,v_mean,emb_V,emb_I]`) |

### Critical Protocol Rules (DO NOT VIOLATE IN ANALYSIS)
1. **Never mix old Table-7 Turning Chatter (`eval_tuned/.../turning_chatter`) with Q2 Turning Chatter (`turning_chatter_eval`)**:
   - The old Table-7 split had severe experiment leakage (10/17 test files shared experiments with train) and LR-edge instability.
   - Always use the **Q2 protocol (`chunk_fw`)** results: `results/unified/rq1_small_7tasks_3seed_summary.csv` (uses `q2tc`), `results/unified/rq1_small_per_checkpoint_7tasks.csv`, `results/unified/rq1_large_per_checkpoint_7tasks.csv`, and `results/unified/rq2_turning_chatter_summary_all.csv`.
2. **Never mix old MLP head results (`cpt_vs_scratch/eval/`) with Table 7 linear probe results (`eval_tuned/`)**:
   - Only Table 7 linear probe results are included in this repo.
3. **Head seed counts differ slightly between Small and Large/v3 on Table 7 tasks**:
   - `rq1_small` (`eval_tuned/fb14112cabd84c55`): **3 head seeds (`42, 43, 44`)**.
   - `rq1_large` and `v3_scaling`: **5 head seeds (`42, 43, 44, 45, 46`)**.
   - Turning Chatter (`n=10` CV repeats) and McMaster (`n=3` LOCO cells) are deterministic (0 head-seed variance).
4. **Sign convention when aggregating across tasks**:
   - Higher is better (`+1`): `tep`, `sk_chemical`, `hydraulic_system`, `turning_chatter`.
   - Lower is better (`-1`): `samyang`, `coal_fired_boiler`, `mcmaster`.
   - Never average raw F1, MSE, and MAE; normalize per task (e.g., pooled `z` or `z_ref` using Small's per-task `SD_seed`, or relative gain vs. Public MOMENT `A0`).
5. **SK Chemical RevIN caveat**:
   - `sk_chemical` (`L=16`) suffers from RevIN removing channel DC levels (`0.430/0.444` vs. Raw Linear `0.993` and `stats only` `0.995`; see `results/rq0_domain_gap/eval/sk_revin_stats/`). Keep it in the 7-task table for transparency, and cite the RevIN trade-off analysis explicitly in Discussion.

---

## 2. One-Stop Unified CSV Index (`results/unified/`)

| File | Granularity | Key Columns | Use For |
|---|---|---|---|
| `rq1_small_7tasks_3seed_summary.csv` | Task × Budget (`2k–128k`) | `task, N, A1_mean, A1_sd, A2_mean, A2_sd, delta, ci_lo, ci_hi, sig, z, A1_vs_A0, A2_vs_A0` | **Primary RQ1 Small 3-seed 7-task table & pooled z** (uses Q2 TC `q2tc`) |
| `rq1_small_per_checkpoint_7tasks.csv` | Checkpoint × Task | `label, arm, lr, train_seed, steps, task, metric_name, direction, mean, sd, n_eval_units` | Per-seed / per-LR (`1e-3`, `1e-4`) Small curves, `A0`, `R`, `v3_small` |
| `rq1_small_data_scaling_125_per_checkpoint_7tasks.csv` | Checkpoint × Task (`data_frac=0.125`) | `label, data_frac, arm, arm_code, lr, train_seed, steps, task, metric_name, direction, mean, sd, n_eval_units, protocol` | **RQ1 Small 12.5% Data-Scaling (100% Complete, Canonical 7 Tasks)** — `f0.125_A1/A2 × s0–s2 × 1k–32k` (**36 ckpts × 7 canonical tasks = 252 rows**, including Q2 `turning_chatter_q2` `chunk_fw`). Per-seed val loss & Q2 TC summaries in `results/rq1_small/data_scaling_125/` |
| `rq2_data_scaling_probe_per_checkpoint_7tasks.csv` | Checkpoint × Task (`mask_mode ∈ {fixed,random}`, `data_frac ∈ {0.125,1.0}`) | `label, size, mask_mode, data_frac, arm, arm_code, lr, train_seed, steps, task, metric_name, direction, mean, sd, n_eval_units, protocol, source` | **RQ2 Data-Scaling & Fixed-Mask Probe (Small, A1/A2, s0)** — Fixed-mask 1/8 (`1k–32k`) & Full (`2k–32k`) + 1/8 64k extension (`A1/A2`), canonical 7 tasks |
| `rq2_data_scaling_probe_val_loss.csv` | Run × Phase × Step (`mask_mode`, `data_frac`) | `run, mask_mode, data_frac, arm, arm_code, lr, train_seed, phase, step, epochs, val_loss` | **RQ2 Data-Scaling & Fixed-Mask Full-Val Loss** — Fixed vs. Random (`1/8` & `1.0`, `A1/A2`) + `1/8` 64k extension on 750,923-window val set |
| `rq2_data_scaling_probe_memorization.csv` | Checkpoint (`fixed` & `random` s0 control, `A1/A2`) | `label, mask_mode, data_frac, arm, arm_code, lr, train_seed, steps, epochs, n_windows, mse_fixed_mask, mse_fresh_mask, memo_gap_b_minus_a` | **RQ2 Fixed-Mask Memorization Diagnostic** — 50,000 fixed-seed train windows, `(b) fresh - (a) fixed` MSE gap |
| `rq1_large_per_checkpoint_7tasks.csv` | Checkpoint × Task | `label, arm, lr, train_seed, steps, task, metric_name, direction, mean, sd, n_eval_units` | **Primary RQ1 Large table** — **Main Large CPT = `lr=3e-4`** (matched with Scratch `lr=3e-4`); `cpt_lr1e-5` is LR sensitivity only |
| `rq1_large_data_scaling_125_per_checkpoint_7tasks.csv` | Checkpoint × Task (`data_frac=0.125`) | `label, data_frac, arm, lr, train_seed, steps, task, metric_name, direction, mean, sd, n_eval_units` | **RQ1 Large 12.5% Data-Scaling (Complete)** — `large_f0.125_cpt_lr3e-4_s0` & `large_f0.125_scratch_lr3e-4_s0` (`1k–32k`, 12 ckpts × 7 tasks = 84 rows) |
| `rq1_large_val_loss_100_vs_125.csv` | Run × Phase × Step (`data_frac ∈ {1.0, 0.125}`) | `run, data_frac, arm, lr, train_seed, phase, step, val_loss` | **Large Pretraining Full-Val Loss (100% vs. 12.5%)** — `cpt lr=3e-4/1e-5` & `scratch lr=3e-4 (s0–s2)` on identical 750,923-window 65-domain full val set |
| `../rq1_large/seed_sd_z/*.csv` | Task (SD) / Checkpoint × Task (z) / Arm × Budget (pooled) | `sd_seed_large, sd_seed_small`; `z_own, z_small`; `z_own_bsf` | **Large own SD_seed & z vs. Large Vanilla** — SD_seed_Large = sqrt(mean_N var_{s0–s2}) from Scratch `lr=3e-4` s0–s2 at 2k–64k (replaces borrowed Small SD_seed). Script: `src/rq1_large/compute_large_seed_sd_z.py` |
| `v3_scaling_7tasks_comparison.csv` | Model Size × Task | `size, task, metric, n, vanilla_mean, v3_mean, delta, ci_lo, ci_hi, rel_gain_pct, verdict` | **Scaling / Practical Impact (`v3_{small,base,large}` vs. Vanilla)** |
| `rq2_fe_all_encoders_1k_16k.csv` | Encoder × Budget (`1k–16k`) | `encoder, corpus, arm, steps, mcmaster_mae, paderborn_ba, cnc_mae, ...` | **RQ2 16-family matrix** (`R/M/B/RM/RB/MB/RMB` × `CPT/SCR`) |
| `rq2_mb_3seed_summary.csv` | Corpus (`M/B/MB`) × Arm × Budget | 3-seed mean/SD for `M`, `B`, `MB` (`1k–16k`) | **RQ2 multi-seed robustness** |
| `rq2_unseen5_per_checkpoint.csv` | Checkpoint × Unseen-5 Task | `label, corpus, arm, train_seed, steps, task, mean, sd, rel_gain_vs_a0_pct, z_vs_a0` | **RQ2 Unseen-5 per-checkpoint** (`M/B/MB` × `CPT/Scratch` × 3 seeds × `1k–64k`) |
| `rq2_unseen5_3seed_summary.csv` | Corpus × Arm × Budget × Task | 3-seed mean/SD, `rel_gain_vs_a0_pct`, `z_vs_a0`, `unseen5_aggregate` | **RQ2 Unseen-5 performance curves & summary tables** |
| `rq2_scratch_ext_1k_64k.csv` | Corpus × Budget (`1k–64k`) | Long-format Scratch extension (`32k`, `64k`) across tasks | **RQ2 high-budget positive cross-domain transfer (`MB` vs. target-only)** |
| `rq2_turning_chatter_summary_all.csv` | Encoder × Condition (`emb`, `emb+amp`) | `chunk_fw_mean, chunk_fw_sd, file_mean, chunk_mean` | **RQ2 Turning Chatter (`chunk_fw`)** across all 86 encoders |
| `rq2_turning_chatter_grid_emb.csv` | Corpus × Arm × Budget (`1k–64k`) | Pivot grid of Turning Chatter `chunk_fw` (`emb`) | Quick RQ2 TC budget lookup |
| `rq2_large_per_checkpoint_7tasks.csv` | Checkpoint × Task (`B/MB/M`, Large) | `label, size, corpus, arm, lr, train_seed, steps, task, metric_name, direction, mean, sd, n_eval_units, protocol` | **RQ2 Large Domain Composition (Canonical 7 Tasks)** — `B`/`MB` × `CPT`/`Scratch` 100% complete (`1k–32k`, 24 ckpts × 7 tasks = 168 rows) + `M:CPT` `1k–4k` (21 rows; `M` remaining in-flight). Summary in `results/rq2_domain_composition/large_rq2/summary_tables.md` |
| `rq2_large_val_loss_rmb.csv` | Run × Budget (`B/MB/M`, Large) | `run, corpus, arm, lr, train_seed, steps, loss_R, loss_M, loss_B, primary_mean3, pooled_all_val` | **RQ2 Large Per-Field (`R/M/B`) Validation Reconstruction Loss** on 66,651-window shared val set (`by_dataset` breakdown in `results/rq2_domain_composition/large_rq2/val_loss_rmb_by_dataset.csv`) |
| `rq0_linear_probe_summary.csv` | Domain × Task × Baseline/Model | Naive, Seasonal, Raw Linear, `vanilla_large`, `v3_large` | **RQ0 Domain Gap (LP)** + general-domain forgetting check |
| `rq0_imputation_summary.csv` | Domain × Task × Model | Mean, Linear interp, `vanilla`, `v3` masked MSE | **RQ0 Zero-shot Imputation** |
| `rq1_large_imputation_forgetting.csv` | Large Checkpoint × Pile/General Split | Zero-shot imputation MSE on Time-Series Pile (34k windows) + General 3 (ETTh1/Weather/Exchange) | **MOMENT-1-Large Catastrophic Forgetting Check** (CPT vs. Scratch vs. Vanilla) |
| `forgetting_small_imputation.csv` | Small Checkpoint × Pile/General Split | Zero-shot imputation MSE (`0k–128k`) on Pile + General 3 | **MOMENT-1-Small Catastrophic Forgetting (Zero-shot)** |
| `forgetting_small_head_refit.csv` | Small Checkpoint × Pile/General Split | Frozen-encoder reconstruction head refit on Pile + General 3 (`0k–128k`) | **MOMENT-1-Small Representation-level Forgetting Check (Head-Refit)** |
| `forgetting_large_head_refit.csv` | Large Checkpoint × Pile/General Split | Frozen-encoder reconstruction head refit on Pile + General 3 (`2k–128k`) | **MOMENT-1-Large Representation-level Forgetting Check (Head-Refit)** |

---

## 3. Additional Rich Raw Artifacts Included

- **Training / Validation Reconstruction Loss Curves (Small 65-domain)**:
  - `results/rq1_small/report_json/loss_summary.json` (val recon loss & train loss for `A1 1e-3`, `A2 1e-3`, `A1 1e-4`, `2k–128k`)
- **Cross-Budget Equivalence & Block-Bootstrap CIs (Small)**:
  - `results/rq1_small/report_json/cross_budget.json`, `bootstrap_table7.json`, `naive_baselines.json`, `svm_compare.json`
  - `results/rq1_small/seven_task/best_so_far_results_q2tc.json` (best-so-far envelope across 7 tasks)
- **Regime / Condition OOD Analysis (TEP late-regime, Hydraulic pump leak)**:
  - `results/rq1_small/report_json/regime_condition_ood_summary.md` and `.json`
- **RQ0 Deep Details (SK RevIN stats, PatchTST baselines, Forecast skip-residual, Small imputation/forgetting)**:
  - `results/rq0_domain_gap/REPORT.md`
  - `results/rq0_domain_gap/eval/sk_revin_stats/{vanilla_large,v3_large}.json`
  - `results/rq0_domain_gap/eval/patchtst_mfg_{cls,fc,reg}.json`
- **Corpus Audit & Pile Composition**:
  - `results/rq0_domain_gap/corpus_audit_v3/{audit_report.md,paper_tables.md,corpus_summary.json,dataset_audit.csv}`
  - `results/rq0_domain_gap/pile_counts.json`
- **Checkpoint Provenance & HuggingFace Mapping**:
  - `checkpoints/HF_CHECKPOINT_MANIFEST.csv` (SHA-256, bytes, group, local path, HF relative path)
  - `checkpoints/HF_STORAGE_SUMMARY.md`
- **Consolidated Detailed Reports & Protocol Audits (`docs/reports/`, 31 files)**:
  - `docs/reports/rq1_mechanisms/`: `probe_0_2k_report.md`, `direction_cka_report.md`, `layer_reuse_pilot_notes.md`, `pilot_lr_summary_vs_public.md`
  - `docs/reports/protocol_and_ood_audits/`: `tc_loeo_diag_part{1,2}.md`, `tc_loeo_audit.json`, `id_ood_{summary,task1,task2}.md`, `tep_late_regime.md`
  - `docs/reports/rq2_downstream_and_similarity/`: `downstream_pilots_FINAL_REPORT.md`, `paderborn_{REPORT,data_audit}.md`, `cnc_milling_{REPORT,data_audit}.md`, `catch22_rmb_downstream_REPORT.md`, `dats14_domain_similarity_report.md`
  - `docs/reports/corpus_and_tasks_spec/`: `frequency_evidence.md`, `source_verification_summary.md`, `DOWNSTREAM_TASKS.md`, `EXPERIMENTAL_SETUP.md`
  - `docs/reports/v3_and_exploratory/`: `v3_retrain_changes_{detail,summary}.md`, `rho1_filter_REPORT.md`, `rho1_comparison_vs_unfiltered.md`, `lora_cpt_{README,summary}.md`, `label_eff_small_base_large.md`, `v3_seed_summary_{large,small_base}.md`

---

## 4. Known In-Flight Experiments (as of 2026-11-30 09:40 KST)

Completed since initial release (now included in `results/unified/` and `checkpoints/HF_CHECKPOINT_MANIFEST.csv`):
- `large_cpt_lr3e-4_s0` (100% data): `N=2000, 4000, 8000, 16000, 32000, 64000` (all 7 canonical tasks complete)
- `large_scratch_lr3e-4_s0` (100% data): `N=128000` (all 7 canonical tasks complete)
- `large_cpt_lr3e-4_s0` (100% data): `N=128000` stage 3 (7 tasks + full val loss 0.2133) — 7-task mean gain 7.45% (64k: 7.76%, plateau)
- `large_scratch_lr3e-4_s1/s2` (100% data): `N=2000–16000` decay + 7 tasks + full val loss → **Large Scratch now 3 seeds at every budget 2k–64k**
- Large own SD_seed & z (`results/rq1_large/seed_sd_z/`)
- `large_f0.125_cpt_lr3e-4_s0` & `large_f0.125_scratch_lr3e-4_s0` (12.5% data scaling): `N=1000..32000` (12 checkpoints × 7 canonical tasks = 84 rows + full val loss complete)
- `f0.125_A1/A2` Small 12.5% data scaling: **all 36 checkpoints (`s0–s2 × 1k–32k`) × 7 canonical tasks = 252 rows complete**, including Q2 `turning_chatter_q2` (`chunk_fw`) + per-seed val loss (`results/unified/rq1_small_data_scaling_125_per_checkpoint_7tasks.csv`, `results/rq1_small/data_scaling_125/`)
- Small & Large Catastrophic Forgetting (Zero-Shot Imputation + Frozen-Encoder Head Refit)
- RQ2 Unseen-5 3-seed evaluation (`results/rq2_domain_composition/q2_unseen5/`)
- Large RQ2 (`B`, `MB` × `CPT`/`Scratch`, `lr=3e-4`, `s0`, `1k–32k`): **24 checkpoints × 7 canonical tasks = 168 rows + per-field `R/M/B` val loss complete** (`results/unified/rq2_large_per_checkpoint_7tasks.csv`, `results/unified/rq2_large_val_loss_rmb.csv`, `results/rq2_domain_composition/large_rq2/summary_tables.md`)
- 31 detailed reports & protocol audits consolidated under `docs/reports/`

Currently still running on the cluster:
- Large RQ2 `M:CPT` (`1k–4k` complete and included; `8k–32k` decay + 7-task eval in-flight) & `M:Scratch` (resumed from `step_22000` -> `28,800` stable + `1k–32k` decay/eval in-flight)

Once those runs finish and are evaluated, run:
```bash
/mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/collect_unified_results.py
/mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/build_hf_manifest.py --workers 16
```
to automatically update `results/unified/rq1_large_per_checkpoint_7tasks.csv` and `checkpoints/HF_CHECKPOINT_MANIFEST.csv`.
