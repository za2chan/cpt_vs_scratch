#!/usr/bin/env python
"""Stage 2b — assemble the v2 (corrected-loader) corpus records without a full rebuild.

The v5 loader (final_retrain_v2) differs from the trained run's loader only in
  (1) blank-name columns treated as index columns   — affects only Pump sensor data
      (schema scan of all 17,495 Awesome / post_awesome parquet files),
  (2) per-domain rules skip_if_sibling / exclude_files and new KAMP entries
      — affect only Panasonic 18650PF and the 16 KAMP folders,
  (3) KAMP read by the same loader instead of KAMP_Univariate_Dataset.
Every other dataset goes through unchanged code and rules, so its records are exactly
those of the audited run. This script takes the audited records (outputs/rebuild),
removes the changed datasets and inserts their v5 records (outputs_v2_changed/rebuild_smoke).
Window hashes are merged the same way so duplicate statistics can be recomputed.

Usage: python3 scripts/audit_merge_v2.py
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT = Path(__file__).resolve().parents[1]
V1 = AUDIT / "outputs/rebuild"
CH = AUDIT / "outputs_v2_changed/rebuild_smoke"
# later rebuilds of a few datasets override the records of CH (applied in order)
CH_OVERRIDES = [AUDIT / "outputs_v2_changed2/rebuild_smoke"] + [
    Path(p) for p in os.environ.get("MERGE_EXTRA_OVERRIDES", "").split(":") if p]
OUT = Path(os.environ.get("MERGE_OUT", str(AUDIT / "outputs_v2/rebuild")))
CHANGED_AWESOME = {"Panasonic 18650PF Li-ion Battery Data", "Pump sensor data"}


def _load(path, dtype):
    """Window arrays of a rebuild; a rebuild with 0 windows may not have written them."""
    return np.load(path) if path.exists() else np.zeros(0, dtype)


def apply_overrides():
    """Fold CH_OVERRIDES into a combined changed-record folder (CH_COMB) and return it."""
    comb = Path(os.environ.get("MERGE_COMBINED", str(AUDIT / "outputs_v2_changed_combined")))
    if comb.exists():
        shutil.rmtree(comb)
    comb.mkdir()
    base = CH
    for ov in [o for o in CH_OVERRIDES if o.exists()]:
        po, pb = pd.read_csv(ov / "awesome_pieces.csv.gz"), pd.read_csv(base / "awesome_pieces.csv.gz")
        repl = set(pd.read_csv(ov / "awesome_files.csv").dataset) | set(po.dataset)
        hashes = {}
        for sp in ("train", "val"):
            dt = {"hash": np.uint64, "prefix": np.uint64, "nunique": np.uint8}
            arrs = {k: _load(base / f"awesome_{sp}_{k}.npy", dt[k]) for k in dt}
            keep = np.zeros(len(arrs["hash"]), bool)
            k = pb[(pb[f"n_{sp}"].fillna(0) > 0) & ~pb.dataset.isin(repl)]
            for s0, n in zip(k[f"{sp}_start"].astype(np.int64), k[f"n_{sp}"].astype(np.int64)):
                keep[s0:s0 + n] = True
            for key in arrs:
                np.save(comb / f"awesome_{sp}_{key}.npy",
                        np.concatenate([arrs[key][keep], _load(ov / f"awesome_{sp}_{key}.npy", arrs[key].dtype)]))
        kb = pb[~pb.dataset.isin(repl)].copy()
        for sp in ("train", "val"):
            m = kb[f"n_{sp}"].fillna(0) > 0
            kb.loc[m, f"{sp}_start"] = np.r_[0, np.cumsum(kb.loc[m, f"n_{sp}"].astype(np.int64))[:-1]]
            n_keep = int(kb[f"n_{sp}"].fillna(0).sum())
            m2 = po[f"n_{sp}"].fillna(0) > 0
            po.loc[m2, f"{sp}_start"] = n_keep + np.r_[0, np.cumsum(po.loc[m2, f"n_{sp}"].astype(np.int64))[:-1]]
        pd.concat([kb, po], ignore_index=True).to_csv(comb / "awesome_pieces.csv.gz", index=False)
        for name in ("awesome_segments.csv.gz", "awesome_files.csv"):
            a, b = pd.read_csv(base / name), pd.read_csv(ov / name)
            pd.concat([a[~a.dataset.isin(repl)], b], ignore_index=True).to_csv(comb / name, index=False)
        e = json.loads((base / "excluded_columns.json").read_text())
        e = {k: v for k, v in e.items() if k not in repl}
        e.update(json.loads((ov / "excluded_columns.json").read_text()))
        (comb / "excluded_columns.json").write_text(json.dumps(e, ensure_ascii=False, indent=1))
        if base != comb:
            shutil.copy(base / "rebuild_summary_awesome.json", comb / "rebuild_summary_awesome.json")
        base = comb
    return base


def main():
    """Writes only outputs_v2/rebuild (hand-written documents in outputs_v2/ are left alone)."""
    global CH
    CH = apply_overrides()
    if OUT.exists():
        shutil.rmtree(OUT)                 # regenerate the merged records only
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_csv(V1 / "awesome_pieces.csv.gz")
    pc = pd.read_csv(CH / "awesome_pieces.csv.gz")
    # every dataset rebuilt with the v5 loader = every dataset whose files were read (a dataset can
    # end with 0 windows and then has no piece records, e.g. ECO under the binary-column rule)
    changed = set(pd.read_csv(CH / "awesome_files.csv").dataset) | set(pc.dataset)
    assert CHANGED_AWESOME <= changed and set(pc.loc[pc.source == "kamp", "dataset"]), "rebuild set incomplete"

    # window hashes: keep v1 windows of unchanged datasets (index ranges from the piece records)
    merged_hash = {}
    for sp in ("train", "val"):
        h1, q1 = np.load(V1 / f"awesome_{sp}_hash.npy"), np.load(V1 / f"awesome_{sp}_prefix.npy")
        keep = np.zeros(len(h1), bool)
        k = p1[(p1[f"n_{sp}"].fillna(0) > 0) & ~p1.dataset.isin(changed)]
        for s, n in zip(k[f"{sp}_start"].astype(np.int64), k[f"n_{sp}"].astype(np.int64)):
            keep[s:s + n] = True
        hc, qc = np.load(CH / f"awesome_{sp}_hash.npy"), np.load(CH / f"awesome_{sp}_prefix.npy")
        merged_hash[sp] = (np.concatenate([h1[keep], hc]), np.concatenate([q1[keep], qc]))
        np.save(OUT / f"awesome_{sp}_hash.npy", merged_hash[sp][0])
        np.save(OUT / f"awesome_{sp}_prefix.npy", merged_hash[sp][1])

    # piece records: renumber start indices so they address the merged hash arrays
    kept = p1[~p1.dataset.isin(changed)].copy()
    for sp in ("train", "val"):
        n_keep = int((kept[f"n_{sp}"].fillna(0)).sum())
        m = kept[f"n_{sp}"].fillna(0) > 0
        kept.loc[m, f"{sp}_start"] = np.r_[0, np.cumsum(kept.loc[m, f"n_{sp}"].astype(np.int64))[:-1]]
        m2 = pc[f"n_{sp}"].fillna(0) > 0
        pc.loc[m2, f"{sp}_start"] = n_keep + np.r_[0, np.cumsum(pc.loc[m2, f"n_{sp}"].astype(np.int64))[:-1]]
    drop = set(filter(None, os.environ.get("MERGE_DROP_DATASETS", "").split("|")))   # skipped in the target code
    if drop:
        for sp in ("train", "val"):
            allp = pd.concat([kept, pc], ignore_index=True)
            h = np.load(OUT / f"awesome_{sp}_hash.npy"); q = np.load(OUT / f"awesome_{sp}_prefix.npy")
            keep = np.ones(len(h), bool)
            d = allp[allp.dataset.isin(drop) & (allp[f"n_{sp}"].fillna(0) > 0)]
            for s0, n in zip(d[f"{sp}_start"].astype(np.int64), d[f"n_{sp}"].astype(np.int64)):
                keep[s0:s0 + n] = False
            np.save(OUT / f"awesome_{sp}_hash.npy", h[keep]); np.save(OUT / f"awesome_{sp}_prefix.npy", q[keep])
            # renumber starts: subtract the dropped windows that lie before each piece
            ds = d[f"{sp}_start"].astype(np.int64).to_numpy(); dn = d[f"n_{sp}"].astype(np.int64).to_numpy()
            o = np.argsort(ds); ds, dn = ds[o], np.r_[0, np.cumsum(dn[o])]
            for df_ in (kept, pc):
                m = df_[f"n_{sp}"].fillna(0) > 0
                st = df_.loc[m, f"{sp}_start"].astype(np.int64).to_numpy()
                df_.loc[m, f"{sp}_start"] = st - dn[np.searchsorted(ds, st, side="left")]
        kept = kept[~kept.dataset.isin(drop)]; pc = pc[~pc.dataset.isin(drop)]
    pd.concat([kept, pc], ignore_index=True).to_csv(OUT / "awesome_pieces.csv.gz", index=False)
    for sp in ("train", "val"):            # per-window distinct counts (for the channel-cardinality table)
        f = CH / f"awesome_{sp}_nunique.npy"
        if f.exists():
            np.save(OUT / f"awesome_{sp}_nunique_changed.npy", np.load(f))
    for name in ("awesome_segments.csv.gz", "awesome_files.csv"):
        a, b = pd.read_csv(V1 / name), pd.read_csv(CH / name)
        m = pd.concat([a[~a.dataset.isin(changed)], b], ignore_index=True)
        m[~m.dataset.isin(drop)].to_csv(OUT / name, index=False)
    e1 = json.loads((V1 / "excluded_columns.json").read_text())
    e1 = {k: v for k, v in e1.items() if k not in changed and k not in drop}
    e1.update(json.loads((CH / "excluded_columns.json").read_text()))
    (OUT / "excluded_columns.json").write_text(json.dumps(e1, ensure_ascii=False, indent=1))
    s1 = json.loads((V1 / "rebuild_summary.json").read_text())
    sc = json.loads((CH / "rebuild_summary_awesome.json").read_text())
    summ = {
        "mode": "merged: audited records for unchanged datasets + rebuilt records for changed ones",
        "dropped_datasets": sorted(drop),
        "changed_datasets": sorted(changed),
        "awesome": {"cache_n_train": None, "cache_n_val": None,
                    "rebuilt_train": int(len(np.load(OUT / "awesome_train_hash.npy"))), "rebuilt_val": int(len(np.load(OUT / "awesome_val_hash.npy"))),
                    "train_mismatch_windows": None, "val_mismatch_windows": None,
                    "changed_part": sc["awesome"], "unchanged_part_source": "outputs/rebuild (bit-exact vs run cache)"},
        "kamp": {"note": "KAMP read by the Awesome loader in v2; included in 'awesome' counts"},
    }
    (OUT / "rebuild_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps({k: summ["awesome"][k] for k in ("rebuilt_train", "rebuilt_val")}))


if __name__ == "__main__":
    main()
