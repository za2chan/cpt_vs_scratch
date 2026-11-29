# Manufacturing Time-Series Foundation Model Study — Consolidated Code, Protocols & Results

This repository consolidates the finalized code, evaluation protocols, and structured experimental results for our study on **Continued Pretraining (CPT) vs. Scratch Pretraining** and **Domain Composition** for Manufacturing Time-Series Foundation Models (built on `AutonLab/MOMENT-1-{small,base,large}`).

> **For downstream analysis agents**: Start by reading [`ANALYSIS_MANIFEST.md`](./ANALYSIS_MANIFEST.md) and [`protocols/DOWNSTREAM_EVAL_PROTOCOL.md`](./protocols/DOWNSTREAM_EVAL_PROTOCOL.md). All analysis-ready tidy CSVs live in [`results/unified/`](./results/unified/).

---

## Repository Structure

```text
mfg-tsfm-paper/
├── README.md                              # Project overview & refresh/upload guide
├── ANALYSIS_MANIFEST.md                   # Master index for analysis agents (schemas, caveats, canonical paths)
├── protocols/
│   ├── DOWNSTREAM_EVAL_PROTOCOL.md        # Finalized 7-task linear probing protocol & RevIN tradeoff justification
│   ├── table7_protocol.json               # 5-task PyTorch linear probe grid (TEP, SK, Hydraulic, Samyang, Boiler)
│   ├── turning_chatter_protocol.json      # Turning Chatter Q2 nested group CV protocol
│   ├── downstream_protocols.yaml          # Final encoder evaluation protocol (Paderborn, CNC, McMaster)
│   └── final_encoder_eval_DECISIONS.md    # Decision log on top of downstream_protocols.yaml
├── docs/reports/                          # Consolidated experiment reports, audits & exploratory ablations (31 files)
│   ├── rq1_mechanisms/                    # 0->2k early probe, CKA shift, layer reuse, LR pilot
│   ├── protocol_and_ood_audits/           # Turning Chatter LOEO leakage diagnostics, ID/OOD, TEP late-regime
│   ├── rq2_downstream_and_similarity/     # Paderborn/CNC audits, Catch22 & DATS-14 domain similarity reports
│   ├── corpus_and_tasks_spec/             # Frequency audit, source verification, downstream tasks & setup specs
│   └── v3_and_exploratory/                # v3 retrain changelog, RHO-1 filtering, LoRA CPT, label efficiency & seed summaries
├── src/
│   ├── rq0_domain_gap/                    # Corpus audit, Pile reconstruction, RQ0 baselines & SK RevIN ablation
│   ├── rq1_small/                         # Small 65-domain WSD pretraining, Table 7 eval, 7-task aggregation & reporting
│   ├── rq1_large/                         # Large 65-domain WSD pretraining (FastT5) & fast 7-task evaluation
│   ├── rq2_domain_composition/            # Domain split (R/M/B/MB/RM/RB/RMB), training, FE/TC/McMaster eval
│   ├── v3_scaling/                        # v3 CPT (Small/Base/Large) training & 7-task scaling eval
│   └── tools/
│       ├── collect_unified_results.py     # Refresh results/unified/*.csv from raw experiment folders
│       ├── build_hf_manifest.py           # Scan checkpoints, compute SHA-256, build HF storage summary
│       └── upload_to_hf.py                # Safe resumable HuggingFace Hub uploader (--dry-run default)
├── results/
│   ├── unified/                           # ★ One-stop tidy CSVs across RQ0, RQ1 Small/Large, RQ2, v3 Scaling
│   ├── rq0_domain_gap/                    # RQ0 reports, corpus audit v3, Pile counts
│   ├── rq1_small/                         # Small 7-task summaries, vector PDFs, report JSONs, bootstrap CIs, TC/McMaster Q1
│   ├── rq1_large/                         # Large vector PDFs, meeting comparison PDFs & gains CSVs
│   ├── rq2_domain_composition/            # FE main, Unseen-5 vector PDFs, Scratch 64k ext, TC budget grids, McMaster pilots
│   ├── forgetting/                        # Small/Large forgetting vector PDFs & summaries (zero-shot & head-refit)
│   └── v3_scaling/                        # v3 Small/Base/Large vs Public MOMENT comparison tables
├── figures_png/                           # High-res raster PNGs separated at root (exclude this folder for lightweight LLM context)
└── checkpoints/
    ├── HF_CHECKPOINT_MANIFEST.csv         # Complete SHA-256 checkpoint inventory & HF target paths
    └── HF_STORAGE_SUMMARY.md              # Exact GiB storage breakdown by tier/group
```

---

## Research Tracks

1. **RQ0 — Domain Gap & Corpus Audit (`src/rq0_domain_gap/`, `results/rq0_domain_gap/`)**
   - Public MOMENT vs. simple baselines (Naive, Seasonal Naive, Raw Linear, PatchTST) on 7 manufacturing + 3 general benchmarks (Linear Probing & Zero-shot Imputation).
   - Includes SK Chemical RevIN statistics re-injection ablation (`60_sk_revin_stats.py`) and Pile window distribution reconstruction.
2. **RQ1 — Pretraining Budget: CPT vs. Scratch (`src/rq1_small/`, `src/rq1_large/`)**
   - Controlled WSD schedule (`seq=512`, `batch=2048`, 65-domain manufacturing corpus) comparing CPT (`A1`) vs. Scratch (`A2`) across budgets `2k → 128k`:
     - **Small**: 3 pretraining seeds (`s0`–`s2`), `2k–128k`, plus `lr=1e-4` sensitivity.
     - **Large**: `large_cpt_lr1e-5_s0`, `large_cpt_lr3e-4_s0`, and `large_scratch_lr3e-4_s{0,1,2}` (`2k–128k`).
3. **RQ2 — Pretraining Corpus Domain Composition (`src/rq2_domain_composition/`)**
   - Controlled domain subsets (`R`, `M`, `B`, `RM`, `RB`, `MB`, `RMB`) × `{CPT, Scratch}` (`1k–16k`, plus `M/B/MB` 3-seed and Scratch `32k/64k` extension) evaluated on Turning Chatter (`chunk_fw`), McMaster Battery SOC (`cell_macro_mae`), Paderborn, and CNC.
4. **Scaling / Practical Impact (`src/v3_scaling/`)**
   - `final_retrain_v3` (`Small`, `Base`, `Large`) vs. Public `MOMENT-1-{small,base,large}` across all 7 manufacturing tasks.

---

## Refreshing Results & Uploading Checkpoints

When ongoing Large runs finish, refresh the unified CSVs and checkpoint manifest without touching raw experiment directories:

```bash
# 1) Refresh tidy CSVs in results/unified/
/mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/collect_unified_results.py

# 2) Refresh SHA-256 checkpoint manifest & storage summary
/mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/build_hf_manifest.py --workers 16

# 3) Dry-run HuggingFace upload (default safe mode)
/mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/upload_to_hf.py \
  --repo-id postech-lst/mfg-tsfm-checkpoints --tier core

# 4) Execute upload to Private HF repo (idempotent resume)
HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface \
  /mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/upload_to_hf.py \
  --repo-id postech-lst/mfg-tsfm-checkpoints --tier core --execute
```
