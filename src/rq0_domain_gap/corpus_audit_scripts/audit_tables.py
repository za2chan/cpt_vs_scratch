#!/usr/bin/env python
"""Stage 5 — paper_tables.md from dataset_audit.csv + corpus_summary.json (pandas only)."""
import json
from pathlib import Path

import pandas as pd

import os
AUDIT = Path(__file__).resolve().parents[1]
V2 = os.environ.get("AUDIT_V2") == "1"
OUT = Path(os.environ.get("AUDIT_OUT", str(AUDIT / "outputs")))


def n(x):
    return "" if pd.isna(x) else f"{int(x):,}"


def p(x, d=2):
    return "" if x is None or pd.isna(x) else f"{100 * x:.{d}f}%"


def rng(a, b):
    if pd.isna(a):
        return ""
    return f"{int(a)}" if a == b else f"{int(a)}–{int(b)}"


def ksic(r):
    if pd.isna(r.ksic_final):
        return ""
    tag = "" if r.ksic_final_source == "workbook" else ("†" if r.ksic_final_source.startswith("user") else "*")
    return f"C{int(r.ksic_final)} {r.ksic_final_label}{tag}"


def main():
    T = pd.read_csv(OUT / "dataset_audit.csv")
    S = json.loads((OUT / "corpus_summary.json").read_text())
    t = S["totals"]
    L = []
    if V2:
        title = os.environ.get("AUDIT_TABLE_TITLE", "final pretraining corpus (corrected loader v5, `final_retrain_v2`)")
        note = os.environ.get("AUDIT_TABLE_NOTE", "Corpus as produced by the corrected loader (one loader and one rule set for every source). "
                 "Unchanged datasets carry the audited records of the trained run (bit-exact vs its cache); changed datasets were "
                 "rebuilt with the corrected loader.")
        L.append(f"# Paper tables — {title}\n")
        L.append(note + " Dataset = one top-level folder; counts are univariate windows of 512 steps.\n")
    else:
        L.append("# Paper tables — final_post pretraining corpus (verified)\n")
        L.append("All numbers come from `corpus_summary.json` / `dataset_audit.csv` (rebuilt bit-exactly against the run cache; KAMP per-file counts identical to the run log). "
                 "Dataset = one top-level folder. Counts are univariate windows of 512 steps.\n")

    L.append("## Table A. Final corpus summary (main text)\n")
    L.append("| Collection route | Datasets with ≥1 training window | Training windows | Validation windows | Validation ratio | Share of training windows |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for rt in ("Awesome", "KAMP", "Additional public datasets"):
        r = t["by_route"].get(rt)
        if r:
            L.append(f"| {rt} | {r['datasets_train_contributing']} | {r['train_windows']:,} | {r['val_windows']:,} | {p(r['val_ratio'])} | {p(r['train_share'], 1)} |")
    L.append(f"| **Total** | **{t['datasets_train_contributing']}** | **{t['train_windows']:,}** | **{t['val_windows']:,}** | **{p(t['val_ratio'])}** | 100% |\n")
    L.append("| Quantity | Value |\n|---|---|")
    L.append(f"| Window length / stride | 512 / 512 (non-overlapping) |")
    L.append(f"| Cap on windows per dataset | none (`--max_windows_per_domain -1`) |")
    L.append(f"| Largest single dataset | {t['max_share']['dataset']} — {t['max_share']['train_windows']:,} ({p(t['max_share']['share'], 1)}) |")
    L.append(f"| Top-5 / top-10 / top-15 datasets | {p(t['top5_share'], 1)} / {p(t['top10_share'], 1)} / {p(t['top15_share'], 1)} |")
    L.append(f"| Left-padded training windows | {t['padded_train']:,} ({p(t['padded_train_ratio'])}); validation 0 |")
    sm = S["sampler"]
    L.append(f"| Passes over training windows | {sm['epochs']} epochs × {sm['steps_per_epoch']:,} steps × 2,048 = {sm['samples_consumed_total']:,} samples drawn "
             f"({sm['dropped_per_epoch_by_drop_last']:,} windows left out per epoch by `drop_last`) |")
    L.append(f"| Unique training windows | {t['train_windows']:,} |")
    L.append(f"| Datasets allowed by configuration but contributing 0 windows | {t['datasets_zero_windows_allowed_by_config']} (Appendix Table D) |\n")

    L.append("## Table B. Per-dataset contribution (appendix)\n")
    L.append("Channels = cleaned channels per contributing segment (range over segments). Segments = entity/run/flight/batch units after splitting (one file when no split rule).\n")
    cr_path = OUT / "overlap" / "channel_range_reasons.csv"
    cause = {}
    if cr_path.exists():
        CR = pd.read_csv(cr_path)
        for r in CR.itertuples():
            tag = ("S" if r.raw_schemas > 1 else "") + ("+C" if r.raw_schemas > 1 and r.varies_within_same_schema else
                                                       ("C" if r.varies_within_same_schema else ""))
            cause[r.dataset] = tag
        # Robot Arm: every file's header is its first data row, so names differ although all files have the same 73 columns
        for k in cause:
            if k.startswith("Robot Arm"):
                cause[k] = "C"
    L.append("Ch. range: S = files of the dataset have different column sets (schema); C = same columns, but per-segment cleaning "
             "(all-NaN, ≥ 30% missing, constant / binary columns) removes different columns in different segments. "
             "Details: `overlap/channel_range_reasons.csv`.\n")
    L.append("| # | Dataset | Folder / ID | Route | Files | Segments | Channels | Ch. range | Train | Val | Train share | Padded train | KSIC (workbook) |")
    L.append("|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|")
    C = T[T.status == "train_contributing"].sort_values("n_train", ascending=False)
    for i, r in enumerate(C.itertuples(), 1):
        name = r.paper_short_name
        L.append(f"| {i} | {name} | `{r.id}` | {r.route} | {n(r.files_contributing)} | {n(r.segments_contributing)} | "
                 f"{rng(r.channels_clean_min, r.channels_clean_max)} | {cause.get(r.paper_short_name, '')} | {n(r.n_train)} | {n(r.n_val)} | {p(r.train_share)} | {n(r.padded_train) if r.padded_train else ''} | {ksic(r)} |")
    L.append("")
    if not V2:
      L.append("Notes: (a) Panasonic 18650PF — each test is stored as `….parquet` and `…_meas.parquet` and both were read; "
             "175,362 training windows contain 87,341 distinct contents. (b) All training windows: 12,373,176, of which "
             "11,737,060 are distinct by content. (c) C-MAPSS = the `CMAPSS Jet Engine Simulated Data` copy (2 engines ≥ 512 cycles). "
             "(d) KAMP channels include label / ID / date columns (no per-dataset exclusion in the KAMP loader).\n")
    else:
      L.append("Notes: (a) C-MAPSS = the `CMAPSS Jet Engine Simulated Data` copy (2 engines ≥ 512 cycles). "
               f"(b) {S['duplicates_within_pretraining']['distinct_windows']:,} of {S['duplicates_within_pretraining']['windows_total']:,} "
               "training + validation windows are distinct by content (identical windows are mostly constant or two-valued stretches "
               "and repeated flight-condition traces in N-CMAPSS).\n")

    L.append("## Table G. Sources of the contributing datasets (appendix)\n")
    L.append("Official title, DOI and URL as given by the original provider (checked against the local files; "
             "`evidence/source_check/source_verification.csv`). Kaggle re-uploads are cited through their original source.\n")
    L.append("| Dataset | Official title (provider) | DOI | URL | Match |\n|---|---|---|---|---|")
    for r in C.itertuples():
        g = lambda v: "" if not isinstance(v, str) else v.replace("|", "/")
        L.append(f"| {r.paper_short_name} | {g(r.official_title)} | {g(r.doi)} | {g(r.canonical_url).split(' ')[0]} | {g(r.source_match_status)} |")
    L.append("")

    L.append("## Table C. Held-out and excluded datasets (appendix)\n")
    L.append("| Folder / ID | Route | Decision | Reason class | Detail | Duplicate / relation |")
    L.append("|---|---|---|---|---|---|")
    X = T[T.status.isin(["held_out", "excluded"] + ([] if V2 else ["not_on_disk"]))].sort_values(["status", "id"])
    gone = set(T.loc[T.status == "not_on_disk", "id"]) if V2 else set()
    for r in X.itertuples():
        if V2 and isinstance(r.duplicate_relation, str) and any(g in r.duplicate_relation for g in gone | {"re-upload"}):
            r = r._replace(duplicate_relation="")
        st = r.status if r.status != "not_on_disk" else f"{r.role_decision} (folder not on disk)"
        L.append(f"| {r.id} | {r.route} | {st} | {r.decision_reason_class if isinstance(r.decision_reason_class, str) else ''} | "
                 f"{r.decision_reason_detail if isinstance(r.decision_reason_detail, str) else ''} | {r.duplicate_relation if isinstance(r.duplicate_relation, str) else ''} |")
    L.append("")

    L.append("## Table D. Allowed by configuration, 0 windows after the final split (appendix)\n")
    L.append("| Folder / ID | Route | Reason (from rebuild records) |\n|---|---|---|")
    for r in T[T.status == "zero_windows"].itertuples():
        L.append(f"| {r.id} | {r.route} | {r.zero_window_reason} |")
    L.append("")

    L.append("## Table F. KSIC division-C coverage of the final contributing datasets\n")
    L.append("KSIC = Korean Standard Industrial Classification, 10th revision, section C (manufacturing), two-digit divisions. "
             "Source: the KSIC workbook's 도메인 column (name-mapped to codes; reproduces the original Figure 2 counts), "
             "replaced for 10 datasets by the 2026-10-28 review (`scripts/ksic_review.csv`; * review, † user decision). "
             "All 68 contributing datasets are given a section-C division.\n")
    L.append("| KSIC | Division (workbook label) | Datasets | of which reviewed | Training windows | Share |\n|---|---|---:|---:|---:|---:|")
    tot = C.n_train.sum()
    for (code, lab), g in C.groupby(["ksic_final", "ksic_final_label"]):
        rv = int((g.ksic_final_source != "workbook").sum())
        L.append(f"| C{int(code)} | {lab} | {len(g)} | {rv} | {int(g.n_train.sum()):,} | {p(g.n_train.sum() / tot, 1)} |")
    L.append(f"| **Total** | | **{len(C)}** | **{int((C.ksic_final_source != 'workbook').sum())}** | **{int(tot):,}** | 100% |")
    L.append(f"\nDistinct KSIC divisions: {C.ksic_final.nunique()} of 25.\n")
    L.append("Reviewed assignments: " + "; ".join(
        f"`{r.id}` → C{int(r.ksic_final)} ({'user decision' if r.ksic_final_source.startswith('user') else 'review'}; workbook "
        f"{'none' if pd.isna(r.ksic_code) else 'C' + str(int(r.ksic_code))})" for r in C[C.ksic_final_source != "workbook"].itertuples()) + "\n")

    if V2:
        L.append("## Table E. Final preprocessing settings (identical for every source: Awesome, KAMP, additional public datasets)\n")
        L.append("""| Step | Rule |
|---|---|
| File selection | all `*.parquet` of a dataset folder, minus per-dataset `file_filter` / `exclude_files` (summary tables, label-only files, metadata, derived copies) and duplicate exports (`skip_if_sibling`); `skip: true` datasets are not read |
| Column exclusion | per-dataset `exclude_cols` / `exclude_patterns`: time and calendar fields, row indices, IDs and lot numbers, labels and inspection results, status / alarm / error codes, cumulative counters; columns named `Unnamed*`, `index` or blank; split keys after splitting; object columns unless ≥ 50% parse as numbers after stripping surrounding brackets |
| Entity / run split | per-dataset `segment` rule (entity column, time reset, row-aligned key file, or lot when every lot restarts the process), applied before column exclusion and cleaning |
| Missing values | per segment: drop all-NaN columns and columns with ≥ 30% missing; NaN runs < 32 rows linearly interpolated (edge runs extended); NaN runs ≥ 32 rows (incl. leading/trailing) cut the column, each NaN-free piece windowed separately, pieces < 512 rows dropped |
| Constant and binary columns | per segment: columns with ≤ 2 distinct observed values are dropped (the loader also drops columns with std < 1e-6; on the v3 corpus every such column is constant/binary or yields no window, so the two formulations give the identical corpus — `outputs_v3/overlap/column_std_rule.csv.gz`) |
| Minimum length / width | segment ≥ 512 rows, ≥ 1 channel |
| Windows | per channel, length 512, stride 512 from the piece start; tail remainder < 512 discarded |
| Short series | ManyWells only (`pad_short min_len 256`): 500-row wells → one left-zero-padded window per channel (12 pad steps), input_mask = 0 on the padding |
| Window checks | NaN/±Inf → 0; drop windows with non-finite float32 std, then windows with std < 1e-6 (padded windows: std over observed steps) |
| Train / validation split | per column piece, after all cleaning: if ≥ 2 windows, the last `max(1, int(n·0.02))` → validation; a single window → training; padded windows → training |
| Masking / loss | masked patches drawn among fully observed patches; loss on masked ∩ observed positions; normalisation over observed positions; interpolated positions count as observed |
| Validation use | per-epoch loss only; no early stopping; final checkpoint after epoch 2 |
""")
    else:
        L.append("## Table E. Final preprocessing settings (as executed)\n")
        L.append("""| Step | Awesome + Additional public (AwesomePretrain_Dataset) | KAMP (KAMP_Univariate_Dataset) |
    |---|---|---|
    | File selection | `file_filter` / `file_regex` per dataset (domain_config.yaml); `skip: true` folders not read | all `*.parquet` with ≥512 rows and ≥3 raw numeric columns |
    | Column exclusion | per-dataset `exclude_cols` / `exclude_patterns` (time, index, ID, label, status, counters) + split keys; non-numeric columns (object columns kept only if ≥50% parse as numbers) | `Unnamed*`/`index` only — **no** per-dataset exclusion; numeric time/ID columns stay as channels |
    | Entity / run split | per-dataset `segment` rule (group / time_reset / aligned_group), applied **before** column exclusion and cleaning | none (one file = one series) |
    | Missing rate | column dropped if missing ≥ 30%, computed **per segment** | per file |
    | Short gaps | NaN runs < 32: linear interpolation (interior), edge extension (leading/trailing) | **all** gaps interpolated regardless of length |
    | Long gaps | NaN runs ≥ 32 (incl. leading/trailing) cut the column; each NaN-free piece windowed separately; pieces < 512 dropped | not cut (interpolated) |
    | Strategy T (ECO, battery cycle life) | transposed; **all** gaps interpolated (no 32-step cut on this path) | — |
    | Timestamp gaps without NaN | not cut | not cut |
    | Constant columns | column std < 1e-6 (pandas, on the interpolated column) dropped | not applied at column level |
    | Minimum length | segment ≥ 512 rows (`--awesome_min_rows 512`) | file ≥ 512 rows, ≥ 3 cleaned columns |
    | Windows | per channel, length 512, stride 512, from the piece start; the tail remainder < 512 is discarded | same |
    | Short series | **only ManyWells** (`pad_short min_len 256`): segments of 256–511 rows → one left-zero-padded window per channel (all observed: 500 rows, 12 pad steps) | none |
    | Non-finite values | ±Inf/NaN in a window replaced with 0 (`nan_to_num`) **before** the window std check; windows with non-finite float32 std dropped | `nan_to_num` → 0; no non-finite std check |
    | Constant windows | window std < 1e-6 dropped (padded windows: std over observed steps only) | window std < 1e-6 dropped |
    | Train/val split | per column piece, after all cleaning: if ≥ 2 windows, last `max(1, int(n·0.02))` windows → val; 1 window → train | same (per column of a file) |
    | Padded windows | always train (single window) | — |
    | Input mask | 1 observed, 0 padding; interpolated / edge-filled positions are 1 | all 1 |
    | Masking / loss | masked patches drawn among fully observed patches; loss on masked ∩ observed positions; normalisation stats over observed positions | same code path (mask all ones) |
    | Validation use | per-epoch loss only; no early stopping; final checkpoint after epoch 2 | same |
    """)

    (OUT / "paper_tables.md").write_text("\n".join(L))
    print("wrote", OUT / "paper_tables.md")


if __name__ == "__main__":
    main()
