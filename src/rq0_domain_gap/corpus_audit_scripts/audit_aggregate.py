#!/usr/bin/env python
"""Stage 4 — aggregate the rebuild records into the deliverables.

Inputs : outputs/meta/*, outputs/rebuild/*, outputs/overlap/* (optional), scripts/dataset_registry.csv
Outputs: outputs/dataset_audit.csv, outputs/corpus_summary.json, outputs/paper_tables.md

Definitions are written into corpus_summary.json next to each number. Values that
could not be established are null (JSON) / empty + a status column (CSV), never 0.

Usage: python3 scripts/audit_aggregate.py        (pandas only; no training code imported)
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import os
AUDIT = Path(__file__).resolve().parents[1]
V2 = os.environ.get("AUDIT_V2") == "1"          # corrected-loader corpus (final_retrain_v2), not yet trained
OUT = Path(os.environ.get("AUDIT_OUT", str(AUDIT / "outputs")))
RB, OV = OUT / "rebuild", OUT / "overlap"
META = AUDIT / "outputs/meta"                    # run evidence + reference documents (shared)
SEQ, BATCH, EPOCHS = 512, 2048, 2
ROUTE = {"awesome": "Awesome", "post_awesome": "Additional public datasets", "kamp": "KAMP"}


def pct(a, b):
    return None if not b else a / b


def main():
    meta = json.loads((META / "meta_evidence.json").read_text())
    inv = pd.DataFrame(json.loads((META / "folder_inventory.json").read_text()))
    reg = pd.read_csv(AUDIT / "scripts/dataset_registry.csv", dtype=str).fillna("")
    rsum = json.loads((RB / "rebuild_summary.json").read_text())
    pieces = pd.read_csv(RB / "awesome_pieces.csv.gz")
    segs = pd.read_csv(RB / "awesome_segments.csv.gz")
    afiles = pd.read_csv(RB / "awesome_files.csv")
    kfiles = pd.read_csv(RB / "kamp_files.csv") if (RB / "kamp_files.csv").exists() else None
    excl = json.loads((RB / "excluded_columns.json").read_text())
    ov = pd.read_csv(OV / "overlap_scan.csv") if (OV / "overlap_scan.csv").exists() else None
    dups = json.loads((OV / "duplicates_within_pretraining.json").read_text()) if (OV / "duplicates_within_pretraining.json").exists() else None

    # ── Awesome / post_awesome per dataset ─────────────────────────────────
    pieces["n_train"] = pieces.n_train.fillna(0).astype(int)
    pieces["n_val"] = pieces.n_val.fillna(0).astype(int)
    for c in ["interp_train", "edge_train", "interp_val", "edge_val", "inf_replaced", "drop_lowstd",
              "drop_nonfinite", "remainder_rows", "edge_pad_windows", "cand_windows", "kept", "padded_len"]:
        pieces[c] = pieces[c].fillna(0).astype(np.int64)
    pieces["plen"] = pieces.piece_end - pieces.piece_start
    pieces["win"] = pieces.n_train + pieces.n_val
    seg_key = ["dataset", "file", "seg"]
    segwin = pieces.groupby(seg_key).agg(win=("win", "sum"),
                                         ch_contrib=("col", lambda s: s[pieces.loc[s.index, "win"] > 0].nunique()),
                                         scal=("plen", "sum")).reset_index()
    sw = segs[segs.seg >= 0].merge(segwin, on=seg_key, how="left")
    sw["win"] = sw.win.fillna(0)
    contrib_seg = sw[sw.win > 0]

    if V2:   # KAMP folders are read by the same loader: give them the KAMP/ prefix used elsewhere
        for df_ in (pieces, segs, afiles, contrib_seg):
            k = df_.source == "kamp"
            df_.loc[k, "dataset"] = "KAMP/" + df_.loc[k, "dataset"]
    rows = []
    for d, p in pieces.groupby("dataset"):
        f = afiles[afiles.dataset == d]
        s = segs[segs.dataset == d]
        cs = contrib_seg[contrib_seg.dataset == d]
        padded = p[p.status == "padded"]
        rows.append(dict(
            id=d, route=ROUTE[p.source.iloc[0]],
            n_train=int(p.n_train.sum()), n_val=int(p.n_val.sum()),
            padded_train=int(padded.n_train.sum()), padded_val=0,
            pad_lengths=";".join(sorted({str(int(x)) for x in padded[padded.kept > 0].padded_len})) or "",
            files_read=len(f), files_contributing=int(((f.n_train + f.n_val) > 0).sum()),
            raw_bytes_contributing_files=int(f[(f.n_train + f.n_val) > 0].size_bytes.sum()),
            raw_bytes_files_read=int(f.size_bytes.sum()),
            segments_windowed_or_padded=int((s.seg >= 0).sum()), segments_contributing=len(cs),
            segments_dropped_short=int((s.status == "dropped_short_segment").sum()),
            segment_rows_min=int(cs.rows.min()) if len(cs) else None, segment_rows_max=int(cs.rows.max()) if len(cs) else None,
            channels_clean_min=int(cs.cols.min()) if len(cs) else None, channels_clean_max=int(cs.cols.max()) if len(cs) else None,
            channels_contributing_min=int(cs.ch_contrib.min()) if len(cs) else None,
            channels_contributing_max=int(cs.ch_contrib.max()) if len(cs) else None,
            multivariate_rows_contributing_segments=int(cs.rows.sum()),
            scalar_values_contributing_segments=int(cs.scal.sum()),
            interp_positions_train=int(p.interp_train.sum()), interp_positions_val=int(p.interp_val.sum()),
            edgefill_positions_train=int(p.edge_train.sum()), edgefill_positions_val=int(p.edge_val.sum()),
            inf_replaced_positions=int(p.inf_replaced.sum()),
            dropped_windows_lowstd=int(p.drop_lowstd.sum()), dropped_windows_nonfinite=int(p.drop_nonfinite.sum()),
            gap_pieces_dropped_short=int((p.status == "gap_piece_dropped_short").sum()),
            padded_cols_dropped_nan=int((p.status == "padded_dropped_nan").sum()),
            tail_remainder_rows_discarded=int(p.remainder_rows.sum()),
            edge_pad_windows=int(p.edge_pad_windows.sum()),
            pieces_with_1_window=int((p.kept == 1).sum()), pieces_with_val=int((p.n_val > 0).sum()),
            pieces_ge2_windows=int((p.kept >= 2).sum()),
        ))
    # domains that were read but produced no piece record at all (all segments dropped / empty)
    for d in set(afiles.dataset) - {r["id"] for r in rows}:
        f = afiles[afiles.dataset == d]
        s = segs[segs.dataset == d]
        rows.append(dict(id=d, route=ROUTE[f.source.iloc[0]], n_train=0, n_val=0, padded_train=0, padded_val=0,
                         files_read=len(f), files_contributing=0, raw_bytes_contributing_files=0,
                         raw_bytes_files_read=int(f.size_bytes.sum()),
                         segments_windowed_or_padded=0, segments_contributing=0,
                         segments_dropped_short=int((s.status == "dropped_short_segment").sum()),
                         dropped_segment_rows_max=int(s.rows.max()) if len(s) else None,
                         segments_empty_after_cleaning=int(f.segments_empty.sum())))
    A = pd.DataFrame(rows)

    # ── KAMP per folder ────────────────────────────────────────────────────
    krows = []
    if kfiles is not None:
        kf = kfiles.copy() if kfiles is not None else pd.DataFrame(columns=["dataset", "status"])
        for c in ["n_train", "n_val", "interp_train", "interp_val", "edge_train", "edge_val", "drop_lowstd",
                  "remainder_rows", "rows", "cols", "cols_contributing", "long_gap_positions_interpolated"]:
            kf[c] = pd.to_numeric(kf[c], errors="coerce")
        for d, f in kf.groupby("dataset"):
            w = f[f.status == "windowed"]
            c = w[(w.n_train + w.n_val) > 0]
            krows.append(dict(
                id="KAMP/" + d, route="KAMP", n_train=int(f.n_train.sum()), n_val=int(f.n_val.sum()),
                padded_train=0, padded_val=0, files_read=int(len(f)), files_selected=int((~f.status.str.startswith("not_selected")).sum()),
                files_contributing=len(c), raw_bytes_contributing_files=int(c.size_bytes.sum()),
                raw_bytes_files_read=int(f.size_bytes.sum()),
                segments_windowed_or_padded=len(w), segments_contributing=len(c),
                segment_rows_min=int(c.rows.min()) if len(c) else None, segment_rows_max=int(c.rows.max()) if len(c) else None,
                channels_clean_min=int(c.cols.min()) if len(c) else None, channels_clean_max=int(c.cols.max()) if len(c) else None,
                channels_contributing_min=int(c.cols_contributing.min()) if len(c) else None,
                channels_contributing_max=int(c.cols_contributing.max()) if len(c) else None,
                multivariate_rows_contributing_segments=int(c.rows.sum()),
                scalar_values_contributing_segments=int((c.rows * c.cols).sum()),
                interp_positions_train=int(f.interp_train.fillna(0).sum()), interp_positions_val=int(f.interp_val.fillna(0).sum()),
                edgefill_positions_train=int(f.edge_train.fillna(0).sum()), edgefill_positions_val=int(f.edge_val.fillna(0).sum()),
                dropped_windows_lowstd=int(f.drop_lowstd.fillna(0).sum()), dropped_windows_nonfinite=None,
                tail_remainder_rows_discarded=int(c.remainder_rows.fillna(0).sum()),
                kamp_long_nan_positions_interpolated=int(f.long_gap_positions_interpolated.fillna(0).sum()),
                status_detail="; ".join(f"{k}={v}" for k, v in f.status.value_counts().items()),
            ))

    K = pd.DataFrame(krows, columns=["id"]) if not krows else pd.DataFrame(krows)
    D = pd.concat([A, K], ignore_index=True)

    # ── merge registry + inventory, decide status ──────────────────────────
    inv2 = inv.rename(columns={"folder": "id"})
    allids = pd.DataFrame({"id": sorted(set(reg.id) | set(inv2.id) | set(D.id))})
    T = allids.merge(reg, on="id", how="left").merge(D, on="id", how="left") \
        .merge(inv2[["id", "skip", "skip_comment", "transpose", "segment", "pad_short", "file_filter",
                     "exclude_cols", "exclude_patterns", "n_files_all", "n_parquet", "n_selected", "bytes_all"]],
               on="id", how="left")
    T["route"] = T.route_x.where(T.route_x.notna() & (T.route_x != ""), T.route_y) if "route_x" in T else T.route
    T = T.drop(columns=[c for c in ("route_x", "route_y") if c in T])
    on_disk = set(inv2.id) | set(K.id) | set(A.id)
    tot_train = int(D.n_train.sum())

    # datasets skipped by the target code but not by the run whose meta/inventory is shared
    # (AUDIT_EXTRA_SKIP="id=reason class=detail|...")
    extra_skip = {}
    for item in filter(None, os.environ.get("AUDIT_EXTRA_SKIP", "").split("|")):
        k, v = item.split("=", 1)
        cls, det = v.split("=", 1)
        extra_skip[k] = (cls, det)
    for k, (cls, det) in extra_skip.items():
        T.loc[T.id == k, ["decision_reason_class", "decision_reason_detail", "role_decision"]] = [cls, det, "excluded"]

    def status(r):
        if r.id in extra_skip:
            return "excluded"
        if r.id not in on_disk:
            return "not_on_disk"
        sk = r.get("skip")
        if isinstance(sk, (bool, np.bool_)) and bool(sk):
            return "held_out" if r.role_decision == "held_out" else "excluded"
        tr, va = r.n_train if not pd.isna(r.n_train) else 0, r.n_val if not pd.isna(r.n_val) else 0
        if tr > 0:
            return "train_contributing"
        if va > 0:
            return "val_only"
        return "zero_windows"
    T["status"] = T.apply(status, axis=1)
    T["train_share"] = T.n_train / tot_train
    T["cache_bytes_train_val"] = (T.n_train.fillna(0) + T.n_val.fillna(0)) * SEQ * 4
    T.loc[T.route == "KAMP", "cache_bytes_train_val"] = np.nan   # KAMP is not cached
    T["val_ratio"] = T.n_val / (T.n_train + T.n_val)

    # zero-window explanation from records
    def zero_reason(r):
        if r.status != "zero_windows":
            return ""
        if r.route == "KAMP":
            return r.get("status_detail", "")
        s = segs[segs.dataset == r.id]
        f = afiles[afiles.dataset == r.id]
        if len(f) == 0:
            return "no file matched the file filter"
        if len(s) == 0:
            return f"{len(f)} file(s) read; no usable numeric column after cleaning"
        return (f"{len(f)} file(s) read; {int((s.status == 'dropped_short_segment').sum())} segment(s) after split, "
                f"all shorter than 512 rows (max {int(s.rows.max())}); no pad_short rule")
    T["zero_window_reason"] = T.apply(zero_reason, axis=1)
    T["excluded_columns_observed"] = T.id.map(lambda d: json.dumps(excl.get(d, {}), ensure_ascii=False)[:1500])
    # ── reference documents: KSIC workbook + strategy document (intended policy) ──
    X = pd.read_csv(META / "reference_ksic_xlsx.csv")
    SD = pd.read_csv(META / "reference_strategy_doc.csv")
    ALIAS = {"NASA_21_N-CMAPSS Turbofan Engine Degradation (was mislabeled Battery)": "NASA_21_Accelerated Battery Life Testing",
             "sml2010": "SML2010", "PHM2018 Ion Mill Etching": "PHM Data Challenge 18"}

    def xname(i):
        if i.startswith("KAMP/"):
            no = int(i.split("/")[1].split("_")[0])
            m = X[(X.sheet == "KAMP") & (X.kamp_no == no)]
            return m.name.iloc[0] if len(m) else None
        return ALIAS.get(i, i)
    T["xlsx_name"] = T.id.map(xname)
    xm = X.drop_duplicates("name").set_index("name")
    for c in ("sheet", "xlsx_decision", "xlsx_nonmfg_note", "xlsx_domain", "ksic_code", "xlsx_sector", "link"):
        T["xlsx_" + c if not c.startswith("xlsx") else c] = T.xlsx_name.map(xm[c]) if c in xm else None
    T = T.rename(columns={"xlsx_ksic_code": "ksic_code", "xlsx_sheet": "xlsx_sheet", "xlsx_link": "xlsx_link"})
    sdm = SD.drop_duplicates("name").set_index("name")
    SALIAS = {"NASA_21_N-CMAPSS Turbofan Engine Degradation (was mislabeled Battery)": "NASA_21_Accelerated Battery Life Testing"}
    sname = T.id.map(lambda i: SALIAS.get(i, i))
    T["strategy_doc_decision"] = sname.map(sdm.strategy_decision)
    T["strategy_doc_strategy"] = sname.map(sdm.strategy)
    T["strategy_doc_windows"] = sname.map(sdm.strategy_windows)
    NONMFG_CONTENT = {"Air Quality", "Beijing PM2.5 Data", "Brent Oil Prices", "Business and Industry Reports",
                      "Individual Household Electric Power Consumption", "sml2010"}

    def field(r):
        if r.status != "train_contributing":
            return ""
        if r.id.startswith("NASA_21"):
            return "needs_review: identity changed (xlsx label assigned as battery data; files are N-CMAPSS turbofan)"
        if r.id == "CMAPSS Jet Engine Simulated Data":
            return "needs_review: xlsx lists CMAPSS as excluded duplicate (label 전기장비); its representative 'Turbofan' row is 기타 운송장비 (31)"
        if pd.isna(r.ksic_code):
            return "needs_review: no KSIC label in the workbook" + (f" (additional sheet sector: {r.xlsx_sector})" if isinstance(r.xlsx_sector, str) else "")
        if isinstance(r.xlsx_nonmfg_note, str):
            return f"needs_review: workbook marks non-manufacturing data ({r.xlsx_nonmfg_note})"
        if r.id in NONMFG_CONTENT:
            return "needs_review: content is not a manufacturing process signal; workbook label kept as-is"
        return "workbook"
    T["field_status"] = T.apply(field, axis=1)
    # final KSIC (C only): workbook label, overridden by the reviewed decisions in ksic_review.csv
    KR = pd.read_csv(AUDIT / "scripts/ksic_review.csv", dtype=str).set_index("id")
    T["ksic_final"] = np.where(T.status == "train_contributing", T.ksic_code, np.nan)
    T["ksic_final_label"] = np.where(T.status == "train_contributing", T.xlsx_domain, None)
    T["ksic_final_source"] = np.where(T.status == "train_contributing", "workbook", None)
    for i, r in KR.iterrows():
        m = T.id == i
        T.loc[m, "ksic_final"] = float(r.ksic_final)
        T.loc[m, "ksic_final_label"] = r.ksic_final_label
        T.loc[m, "ksic_final_source"] = r.decision
        T.loc[m, "ksic_review_basis"] = r.basis

    # downstream / held-out exact-content overlap (audit_overlap.py) — per pretraining dataset
    det = OV / "overlap_matches_detail.csv.gz"
    if det.exists():
        M = pd.read_csv(det)
        M = M.assign(ds=M.matched_datasets.str.split("|")).explode("ds")
        agg = M.groupby("ds").apply(lambda g: "; ".join(
            f"{t}: {len(x)} offsets, max {int(x.n_unique_values.max())} distinct values"
            for t, x in g.groupby("target")))
        T["exact_overlap_downstream_or_heldout"] = T.id.map(agg).fillna("none")
    else:
        T["exact_overlap_downstream_or_heldout"] = "not run"
    dp = OV / "duplicates_profile.csv"
    if dp.exists():
        P = pd.read_csv(dp).set_index("dataset")
        T["windows_in_identical_content_groups"] = T.id.map(P.windows_in_dup_groups)
        T["val_windows_identical_to_a_train_window"] = T.id.map(P.val_windows_identical_to_a_train_window)
    cw = OV / "counter_like_windows.csv"
    if cw.exists():
        W = pd.read_csv(cw).groupby("dataset")[["arithmetic_counter", "monotonic_ramp"]].sum()
        T["arithmetic_counter_windows"] = T.id.map(W.arithmetic_counter)
        T["monotonic_ramp_windows"] = T.id.map(W.monotonic_ramp)

    # source verification (evidence/source_check/source_verification.csv)
    sv_path = AUDIT / "evidence/source_check/source_verification.csv"
    if sv_path.exists():
        SV = pd.read_csv(sv_path).drop_duplicates("id").set_index("id")
        for c_out, c_in in (("official_title", "verified_official_name"), ("doi", "doi"), ("canonical_url", "canonical_url"),
                            ("source_version", "version_or_date"), ("provider_citation", "provider_citation"),
                            ("source_match_status", "match_status"), ("indatlas_entry_url", "indatlas_entry_url"),
                            ("source_notes", "notes")):
            T[c_out] = T.id.map(SV[c_in])

    def short_name(r):
        if r.id.startswith("KAMP/"):
            no = r.id.split("/", 1)[1].split("_", 1)[0]
            title = r.official_title if isinstance(r.get("official_title"), str) else r.id.split("_", 1)[1]
            return f"KAMP-{no} {title.split(' (')[0]}"
        return r.proposed_paper_name if isinstance(r.proposed_paper_name, str) and r.proposed_paper_name else r.id
    T["paper_short_name"] = T.apply(short_name, axis=1)

    order = {"train_contributing": 0, "val_only": 1, "zero_windows": 2, "held_out": 3, "excluded": 4, "not_on_disk": 5}
    T = T.sort_values(["status", "n_train"], key=lambda s: s.map(order) if s.name == "status" else -s.fillna(-1))
    T.to_csv(OUT / "dataset_audit.csv", index=False)

    # ── summary ────────────────────────────────────────────────────────────
    C = T[T.status == "train_contributing"].sort_values("n_train", ascending=False)
    n_tr, n_va = int(D.n_train.sum()), int(D.n_val.sum())
    route_tab = {}
    for rt, g in T[T.status.isin(["train_contributing", "val_only", "zero_windows"])].groupby("route"):
        route_tab[rt] = {"datasets_train_contributing": int((g.status == "train_contributing").sum()),
                         "datasets_val_only": int((g.status == "val_only").sum()),
                         "datasets_zero_windows": int((g.status == "zero_windows").sum()),
                         "train_windows": int(g.n_train.sum()), "val_windows": int(g.n_val.sum()),
                         "val_ratio": pct(g.n_val.sum(), g.n_train.sum() + g.n_val.sum()),
                         "train_share": pct(g.n_train.sum(), n_tr),
                         "padded_train": int(g.padded_train.fillna(0).sum())}
    shares = C.n_train.to_numpy() / n_tr
    tl = meta["train_logs"]
    steps = (n_tr // BATCH) if V2 else int(tl["small"]["steps_per_epoch"].replace(",", ""))
    consumed = steps * BATCH
    summary = {
        "run": {"id": "kamp_awesome_final_post_nomax_{small,base,large}", "log_dir": meta["run_log_dir"],
                "cache": meta["cache"]["dir"], "config_hash": meta["cache"]["cache_config"]["config_hash"]},
        "verification": {
            "awesome_rebuild_bit_exact_vs_cache": rsum["awesome"]["train_mismatch_windows"] == 0 and rsum["awesome"]["val_mismatch_windows"] == 0
                                                   and rsum["awesome"]["rebuilt_train"] == rsum["awesome"]["cache_n_train"]
                                                   and rsum["awesome"]["rebuilt_val"] == rsum["awesome"]["cache_n_val"],
            "awesome_rebuild": rsum["awesome"],
            "kamp_rebuild": rsum["kamp"],
            "kamp_per_file_vs_preflight_log": "see audit_report.md (257/257 file lines identical)",
            "sum_dataset_eq_sum_route_eq_total": None,
            "total_eq_loader_len": None,
        },
        "definitions": {
            "dataset": "one Awesome/post_awesome top-level folder, or one KAMP top-level folder",
            "train_contributing": ">=1 training window in the run",
            "window": "univariate float32 window of 512 steps (one channel of one segment piece)",
            "segment": "unit after entity / batch / flight split (A/T strategies: one file = one segment)",
            "val_ratio": "N_val / (N_train + N_val)",
            "train_share": "dataset training windows / all training windows (KAMP + Awesome + Additional)",
            "scalar_values_contributing_segments": "finite values in the cleaned [T,F] arrays of segments that produced >=1 window (Awesome: sum of NaN-free column pieces; KAMP: rows x kept columns)",
            "multivariate_rows_contributing_segments": "sum of T over contributing segments (after split and cleaning, before windowing)",
            "window_input_positions": "(N_train + N_val) x 512",
        },
        "totals": {
            "train_windows": n_tr, "val_windows": n_va, "val_ratio": pct(n_va, n_tr + n_va),
            "datasets_train_contributing": int(len(C)),
            "datasets_val_only": int((T.status == "val_only").sum()),
            "datasets_zero_windows_allowed_by_config": int((T.status == "zero_windows").sum()),
            "by_route": route_tab,
            "max_share": {"dataset": C.id.iloc[0], "train_windows": int(C.n_train.iloc[0]), "share": float(shares[0])},
            "top5_share": float(shares[:5].sum()), "top10_share": float(shares[:10].sum()), "top15_share": float(shares[:15].sum()),
            "padded_train": int(T.padded_train.fillna(0).sum()), "padded_val": 0,
            "padded_train_ratio": pct(T.padded_train.fillna(0).sum(), n_tr),
            "window_input_positions": (n_tr + n_va) * SEQ,
            "padded_positions": int(pieces.loc[(pieces.status == "padded") & (pieces.kept > 0), "padded_len"].sum()),
            "interpolated_positions_in_windows": int(T.interp_positions_train.fillna(0).sum() + T.interp_positions_val.fillna(0).sum()),
            "edgefilled_positions_in_windows": int(T.edgefill_positions_train.fillna(0).sum() + T.edgefill_positions_val.fillna(0).sum()),
            "multivariate_rows_contributing_segments": int(C.multivariate_rows_contributing_segments.sum()),
            "scalar_values_contributing_segments": int(C.scalar_values_contributing_segments.sum()),
            "raw_bytes_contributing_files": int(C.raw_bytes_contributing_files.sum()),
            "files_contributing": int(C.files_contributing.sum()),
            "segments_contributing": int(C.segments_contributing.sum()),
            "cache_bytes_awesome_train_val": meta["cache"]["files"]["train_windows.bin"]["bytes"] + meta["cache"]["files"]["val_windows.bin"]["bytes"],
        },
        "sampler": {
            "loader": "DataLoader(shuffle=True, drop_last=True, batch_size=2048), RandomSampler without replacement; no WeightedRandomSampler"
                      + (" (data_source awesome with post_awesome and KAMP as extra roots)" if V2 else " (data_source kamp+awesome)"),
            "steps_per_epoch": steps, "epochs": EPOCHS,
            "samples_consumed_per_epoch": consumed, "dropped_per_epoch_by_drop_last": n_tr - consumed,
            "samples_consumed_total": consumed * EPOCHS,
            "unique_training_windows": n_tr,
            "which_windows_dropped": "unverified (shuffle order not logged); expected windows never drawn in both epochs = (dropped)^2/N",
            "expected_never_drawn": (n_tr - consumed) ** 2 / n_tr,
            "nan_inf_skipped_steps": None if V2 else {s: 2 * steps - meta["train_config"]["per_size"][s]["n_step_losses"] for s in ("small", "base", "large")},
            "status": "planned (v2 corpus not trained yet; batch 2048, drop_last, 2 epochs)" if V2 else "as trained",
        },
        "ksic_final": {
            "definition": "KSIC 10th rev. section C two-digit division; workbook 도메인 label mapped by name, replaced for reviewed datasets (scripts/ksic_review.csv)",
            "divisions": int(C.ksic_final.nunique()),
            "by_division": {f"C{int(k)}": {"datasets": int(len(g)), "reviewed": int((g.ksic_final_source != "workbook").sum()),
                                           "train_windows": int(g.n_train.sum())} for k, g in C.groupby("ksic_final")},
            "reviewed": {r.id: {"ksic": f"C{int(r.ksic_final)}", "source": r.ksic_final_source} for r in C[C.ksic_final_source != "workbook"].itertuples()},
        },
        "duplicates_within_pretraining": dups,
        "downstream_heldout_overlap": (pd.read_csv(OV / "overlap_scan.csv").drop(columns=["matched_by_dataset"]).to_dict(orient="records")
                                       if (OV / "overlap_scan.csv").exists() else None),
        "counter_like_windows_total": (pd.read_csv(OV / "counter_like_windows.csv")[["windows", "arithmetic_counter", "monotonic_ramp"]].sum().to_dict()
                                       if (OV / "counter_like_windows.csv").exists() else None),
    }
    # cross-checks
    by_route_tr = sum(v["train_windows"] for v in route_tab.values())
    by_route_va = sum(v["val_windows"] for v in route_tab.values())
    log_tr = int(tl["small"]["total_train"].replace(",", "")); log_va = int(tl["small"]["total_val"].replace(",", ""))
    summary["verification"]["sum_dataset_eq_sum_route_eq_total"] = (n_tr == by_route_tr == int(C.n_train.sum())) and (n_va == by_route_va)
    summary["verification"]["total_eq_loader_len"] = (
        {"rebuilt": [n_tr, n_va], "note": "v2: no training log yet; compare with the v2 preflight when the cache is built"} if V2 else
        {"rebuilt": [n_tr, n_va], "train_log": [log_tr, log_va], "equal": [n_tr, n_va] == [log_tr, log_va]})
    summary["corpus_version"] = ("v2 — corrected loader final_retrain_v2 (loader v5), read-only build, not yet trained" if V2
                                 else "as trained — kamp_awesome_final_post_nomax_*")
    (OUT / "corpus_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else int(o) if isinstance(o, (np.integer,)) else float(o)))
    print(json.dumps(summary["totals"], indent=1, default=str)[:4000])
    print(json.dumps(summary["verification"], indent=1, default=str)[:2000])


if __name__ == "__main__":
    main()
