#!/usr/bin/env python
"""What does the column rule "std < 1e-6 -> drop" remove beyond constant / binary columns?

Runs the v3 loader's file selection, splitting and column cleaning on every dataset
(read-only, cache_dir=None) but builds no windows. For every column removed by the
column-std rule it records:
  * n_distinct  — distinct observed (pre-interpolation) values in the segment;
                  1 = constant, 2 = also removed by the binary rule, >= 3 = removed only by the std rule
  * windows_kept_without_rule — windows of that column (512/512, NaN-gap pieces >= 512 rows)
                  whose float32 std >= 1e-6, i.e. windows the rule removes that the window filter would keep
  * magnitude   — max |value| (for scale-dependent cases)
Writes outputs_v3/overlap/column_std_rule.csv(.gz) and a per-dataset summary.

Usage: AUDIT_CODE_DIR=…/final_retrain_v3 nomax_env/bin/python -B scripts/audit_colstd_rule.py
"""
import json
import time

import numpy as np
import pandas as pd

import audit_common as C

ad, _ = C.import_training_code()
ROWS = []
CTX = {"dataset": None, "file": None, "seg": 0}
_orig_numeric = ad._df_to_numeric_array


def numeric_probe(df, max_missing_rate=0.3):
    """Same steps as the loader up to the column filters; records std-dropped columns, then
    returns the loader's own result."""
    num_df = df.select_dtypes(include="number").copy()
    for col in df.select_dtypes(include="object").columns:
        conv = ad._to_numeric_text(df[col])
        if conv.notna().mean() >= 0.5:
            num_df[col] = conv
    num_df = num_df[[c for c in num_df.columns if not ad._is_index_like(c)]]
    num_df = num_df.dropna(axis=1, how="all")
    miss = num_df.isnull().mean()
    num_df = num_df.drop(columns=miss[miss >= max_missing_rate].index)
    if not num_df.empty and len(num_df) >= C.AWESOME_MIN_ROWS:
        long_gap = ad._long_nan_mask(num_df, ad.LONG_NAN_GAP)
        n_distinct = num_df.nunique(dropna=True)
        filled = num_df.interpolate(method="linear", limit_direction="both").ffill().bfill().dropna(axis=1, how="any")
        sd = filled.std()
        for c in sd[sd < 1e-6].index:
            col = filled[c].to_numpy(np.float32).copy()
            if long_gap is not None:
                col[long_gap[c].to_numpy()] = np.nan
            kept = total = 0
            for a, b in ad._finite_pieces(col):
                piece = col[a:b]
                if len(piece) < C.SEQ_LEN:
                    continue
                n = (len(piece) - C.SEQ_LEN) // C.STRIDE + 1
                w = piece[: n * C.STRIDE].reshape(n, C.SEQ_LEN)
                total += n
                kept += int((np.nan_to_num(w).std(axis=1) >= 1e-6).sum())
            ROWS.append(dict(dataset=CTX["dataset"], file=CTX["file"], column=str(c), segment_rows=len(filled),
                             n_distinct=int(n_distinct[c]), column_std=float(sd[c]),
                             max_abs=float(np.nanmax(np.abs(filled[c].to_numpy()))),
                             windows_total=total, windows_kept_without_rule=kept))
    return _orig_numeric(df, max_missing_rate)


class Probe(ad.AwesomePretrain_Dataset):
    def _process_domain_dir(self, domain, domain_dir):
        CTX["dataset"] = domain
        t0 = time.time()
        super()._process_domain_dir(domain, domain_dir)
        print(f"  {domain}: rows so far {len(ROWS)} ({time.time() - t0:.0f}s)", flush=True)

    def _process_file(self, fp, domain, cfg, max_windows, use_transpose=False):
        CTX["file"] = fp.name
        return super()._process_file(fp, domain, cfg, max_windows, use_transpose)

    def _add_segment_windows(self, arr, max_windows):     # no windows needed
        return 0

    def _add_padded_windows(self, arr, max_windows):
        return 0


def main():
    ad._df_to_numeric_array = numeric_probe
    out = C.assert_outside_protected(C.OUT / "overlap")
    out.mkdir(parents=True, exist_ok=True)
    Probe(awesome_data_dir=str(C.AWESOME_DIR), seq_len=C.SEQ_LEN, stride=C.STRIDE, min_rows=C.AWESOME_MIN_ROWS,
          max_missing_rate=C.MAX_MISSING, max_windows_per_domain=-1, val_split=C.VAL_SPLIT, verbose=False,
          cache_dir=None, extra_data_dirs=[str(C.POST_DIR), str(C.KAMP_DIR)])
    R = pd.DataFrame(ROWS)
    R.to_csv(out / "column_std_rule.csv.gz", index=False)
    if R.empty:
        print("no column removed by the std rule"); return
    R["class"] = np.select([R.n_distinct <= 1, R.n_distinct == 2], ["constant", "binary"], "ge3_distinct")
    S = R.groupby(["dataset", "class"]).agg(columns=("column", "size"), windows_kept_without_rule=("windows_kept_without_rule", "sum")).unstack(fill_value=0)
    S.to_csv(out / "column_std_rule_by_dataset.csv")
    tot = R.groupby("class").agg(columns=("column", "size"), windows_total=("windows_total", "sum"),
                                 windows_kept_without_rule=("windows_kept_without_rule", "sum"))
    print(tot.to_string())
    g = R[R["class"] == "ge3_distinct"]
    print(g.groupby("dataset").agg(columns=("column", "size"), kept=("windows_kept_without_rule", "sum"),
                                   max_abs_median=("max_abs", "median")).sort_values("columns", ascending=False).head(30).to_string())
    print(g.sort_values("windows_kept_without_rule", ascending=False)[["dataset", "column", "n_distinct", "column_std", "max_abs", "windows_kept_without_rule"]].head(25).to_string())


if __name__ == "__main__":
    main()
