#!/usr/bin/env python
"""Stage 3b — profile duplicate windows inside the pretraining corpus.

(Per-match detail for downstream / held-out targets is written by audit_overlap.py
itself: outputs/overlap/overlap_matches_detail.csv.gz.)

For each dataset: windows that belong to an identical-content group, a sample of their
information content (distinct values, longest constant run) and the number of its
validation windows whose content equals some training window. Awesome windows only
are profiled (KAMP windows are not stored); KAMP is still counted in the groups.

Usage: nomax_env/bin/python -B scripts/audit_overlap_detail.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import audit_common as C
from audit_rebuild import RNG_R, PREFIX, win_hash
from audit_overlap import load_index, read_any, numeric_columns

OV = C.OUT / "overlap"


def profile(w):
    w = np.asarray(w, dtype=np.float32)
    d = np.diff(w) != 0
    runs = np.diff(np.flatnonzero(np.r_[True, d, True]))
    return dict(n_unique=int(len(np.unique(w))), longest_const_run=int(runs.max()), std=float(w.std()))


def main():
    labels, full, pre, split = load_index()
    meta = json.loads((C.CACHE_DIR / "cache_config.json").read_text())
    n_at = meta["n_train"]
    mm = {"train": np.memmap(C.CACHE_DIR / "train_windows.bin", dtype="float32", mode="r", shape=(meta["n_train"], C.SEQ_LEN)),
          "val": np.memmap(C.CACHE_DIR / "val_windows.bin", dtype="float32", mode="r", shape=(meta["n_val"], C.SEQ_LEN))}
    n_av = meta["n_val"]
    order = np.argsort(full, kind="stable")
    full_sorted = full[order]
    pre_sorted = np.unique(pre)
    full_set = np.unique(full)

    def awesome_window(gidx):
        if gidx < n_at:
            return mm["train"][gidx]
        if gidx < n_at + n_av:
            return mm["val"][gidx - n_at]
        return None   # KAMP: not stored

    # duplicates inside the corpus (Awesome part), profiled per dataset
    uniq, inv, cnt = np.unique(full, return_inverse=True, return_counts=True)
    dup_idx = np.flatnonzero((cnt[inv] > 1) & (np.arange(len(full)) < n_at + n_av))
    rng = np.random.default_rng(0)
    prof = []
    for ds in sorted(set(labels[dup_idx])):
        ii = dup_idx[labels[dup_idx] == ds]
        smp = rng.choice(ii, size=min(2000, len(ii)), replace=False)
        p = pd.DataFrame([profile(awesome_window(i)) for i in smp])
        prof.append(dict(dataset=ds, windows_in_dup_groups=int(len(ii)),
                         sample=len(smp), median_unique=float(p.n_unique.median()),
                         share_le_8_unique=float((p.n_unique <= 8).mean()),
                         median_longest_const_run=float(p.longest_const_run.median())))
    P = pd.DataFrame(prof).sort_values("windows_in_dup_groups", ascending=False)
    # train/val spanning duplicate groups per dataset
    df = pd.DataFrame({"h": full, "lab": labels, "sp": split})
    g = df[cnt[inv] > 1].groupby("h")
    span = g.sp.nunique()
    tv = df[df.h.isin(span[span > 1].index)]
    P = P.merge(tv[tv.sp == "val"].groupby("lab").size().rename("val_windows_identical_to_a_train_window"),
                left_on="dataset", right_index=True, how="left")
    P.to_csv(OV / "duplicates_profile.csv", index=False)
    print(P.head(30).to_string())


if __name__ == "__main__":
    main()
