#!/usr/bin/env python
"""Stage 3d — trace the exact matches (downstream / held-out ↔ pretraining) to their sources.

For each matched window hash (outputs/overlap/overlap_matches_detail.csv.gz, as-trained run):
  * pretraining side: cache index → piece record → dataset / file / segment / channel index,
    channel index → column name by re-running the run's column cleaning on that file
    (read-only), and the window's distinct values;
  * downstream side: file / column / offset as recorded by the scan.
Writes outputs/overlap/step_match_sources.csv and prints a summary.

Usage: nomax_env/bin/python -B scripts/audit_step_sources.py
"""
import json

import numpy as np
import pandas as pd

import audit_common as C

ad, _ = C.import_training_code()
OV, RB = C.OUT / "overlap", C.OUT / "rebuild"


def cleaned_columns(domain, fp, seg_cfg_group=None):
    """Column order of the cleaned [T, F] array for an unsegmented file (as the run built it)."""
    df = pd.read_parquet(fp)
    rules = ad._get_domain_rules(domain)
    kept = ad._apply_domain_exclusions(df, domain)
    num = kept.select_dtypes(include="number").copy()
    for col in kept.select_dtypes(include="object").columns:
        conv = pd.to_numeric(kept[col], errors="coerce")
        if conv.notna().mean() >= 0.5:
            num[col] = conv
    num = num[[c for c in num.columns if not (str(c).lower().startswith("unnamed") or str(c).lower() == "index")]]
    num = num.dropna(axis=1, how="all")
    miss = num.isnull().mean()
    num = num.drop(columns=miss[miss >= 0.3].index)
    num = num.interpolate(method="linear", limit_direction="both").ffill().bfill().dropna(axis=1, how="any")
    sd = num.std()
    num = num.drop(columns=sd[sd < 1e-6].index)
    return list(num.columns)


def main():
    meta = json.loads((C.CACHE_DIR / "cache_config.json").read_text())
    n_tr = meta["n_train"]
    mm = {"train": np.memmap(C.CACHE_DIR / "train_windows.bin", dtype="float32", mode="r", shape=(n_tr, C.SEQ_LEN)),
          "val": np.memmap(C.CACHE_DIR / "val_windows.bin", dtype="float32", mode="r", shape=(meta["n_val"], C.SEQ_LEN))}
    hashes = {sp: np.load(RB / f"awesome_{sp}_hash.npy") for sp in ("train", "val")}
    pieces = pd.read_csv(RB / "awesome_pieces.csv.gz")
    D = pd.read_csv(OV / "overlap_matches_detail.csv.gz")
    D = D[D.target.str.startswith(("downstream/", "heldout_folder/"))]
    roots = {"awesome": C.AWESOME_DIR, "post_awesome": C.POST_DIR}
    colcache = {}
    rows = []
    for h in sorted(D.window_hash.unique()):
        hv = np.uint64(int(h))
        found = False
        for sp in ("train", "val"):
            for idx in np.flatnonzero(hashes[sp] == hv)[:3]:          # up to 3 copies per window
                p = pieces[(pieces[f"n_{sp}"] > 0) & (pieces[f"{sp}_start"] <= idx)
                           & (pieces[f"{sp}_start"] + pieces[f"n_{sp}"] > idx)]
                if p.empty:
                    continue
                p = p.iloc[0]
                w = np.asarray(mm[sp][idx])
                vals = np.unique(w)
                key = (p.dataset, p.file)
                if key not in colcache:
                    try:
                        colcache[key] = cleaned_columns(p.dataset, roots[p.source] / p.dataset / p.file)
                    except Exception as e:
                        colcache[key] = None
                cols = colcache[key]
                seg_split = isinstance(ad._get_domain_rules(p.dataset).get("segment"), dict)
                cname = (cols[int(p.col)] if cols and not seg_split and int(p.col) < len(cols)
                         else ("(segmented file: name not resolved)" if seg_split else None))
                dn = D[D.window_hash == h]
                rows.append(dict(window_hash=h, split=sp, cache_index=int(idx), dataset=p.dataset, file=p.file,
                                 segment=int(p.seg), channel_index=int(p.col), column=cname,
                                 distinct_values=";".join(f"{v:g}" for v in vals[:4]),
                                 share_first_value=float((w == vals[0]).mean()),
                                 n_downstream_offsets=len(dn),
                                 downstream_targets="|".join(sorted(dn.target.unique())),
                                 downstream_columns="|".join(sorted({f"{f}:{c}" for f, c in zip(dn.file, dn.column)}))[:400]))
                found = True
        if not found:
            dn = D[D.window_hash == h]
            rows.append(dict(window_hash=h, dataset="(KAMP window — not stored)", n_downstream_offsets=len(dn),
                             downstream_targets="|".join(sorted(dn.target.unique())),
                             downstream_columns="|".join(sorted({f"{f}:{c}" for f, c in zip(dn.file, dn.column)}))[:400]))
    R = pd.DataFrame(rows)
    R.to_csv(OV / "step_match_sources.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    g = R.groupby(["dataset", "column"], dropna=False).agg(windows=("window_hash", "nunique"),
                                                         values=("distinct_values", lambda s: "|".join(sorted(set(map(str, s)))[:3])))
    print(g.sort_values("windows", ascending=False).to_string())
    # v2: are its matches a subset of the as-trained matches?
    v2 = C.AUDIT_DIR / "outputs_v2/overlap/overlap_matches_detail.csv.gz"
    if v2.exists():
        V = pd.read_csv(v2)
        V = V[V.target.str.startswith(("downstream/", "heldout_folder/"))]
        print("v2 matched windows:", V.window_hash.nunique(), " of which also matched in the as-trained run:",
              len(set(V.window_hash) & set(D.window_hash)))


if __name__ == "__main__":
    main()
