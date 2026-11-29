#!/usr/bin/env python
"""Stage 3e — low-cardinality (discrete state / flag) channels in the v2 corpus.

Channel = (dataset, file, segment, column); NaN-gap pieces of one column are one channel.
A channel's cardinality = max over its windows of the number of distinct float32 values
(training + validation windows only; discarded tails are not seen). Per window the
distinct count is exact up to 64.

Sources of the per-window counts:
  * unchanged datasets — computed from the as-trained cache memmap (mode="r"),
  * the 18 datasets rebuilt with the v5 loader — outputs_v2_changed/rebuild_smoke/*_nunique.npy.
Writes outputs_v2/overlap/low_cardinality_channels.csv (per dataset) and prints the totals.

Usage: nomax_env/bin/python -B scripts/audit_flag_channels.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import audit_common as C
from audit_rebuild import win_nunique

AUDIT = C.AUDIT_DIR
V1, CH, V2 = AUDIT / "outputs/rebuild", AUDIT / "outputs_v2_changed_combined", AUDIT / "outputs_v2"
BINS = [(1, 2, "<=2"), (3, 3, "3"), (4, 5, "4-5"), (6, 10, "6-10"), (11, 64, ">10")]


def cache_nunique(sp, n):
    f = V1.parent / "overlap" / f"window_nunique_{sp}.npy"      # cached result (audit folder)
    if f.exists():
        return np.load(f)
    mm = np.memmap(C.CACHE_DIR / f"{sp}_windows.bin", dtype="float32", mode="r", shape=(n, C.SEQ_LEN))
    out = np.zeros(n, np.uint8)
    for b in range(0, n, 100_000):
        out[b:b + 100_000] = win_nunique(np.ascontiguousarray(mm[b:b + 100_000]).view(np.uint32))
    np.save(C.assert_outside_protected(f), out)
    return out


def piece_table(pieces, nun):
    """Per piece: max distinct count over its train and val windows."""
    mx = np.zeros(len(pieces), np.uint8)
    for sp in ("train", "val"):
        k = pieces[f"n_{sp}"].fillna(0).to_numpy(np.int64)
        s = pieces[f"{sp}_start"].fillna(0).to_numpy(np.int64)
        for i in np.flatnonzero(k > 0):
            mx[i] = max(mx[i], nun[sp][s[i]:s[i] + k[i]].max())
    return mx


def main():
    meta = json.loads((C.CACHE_DIR / "cache_config.json").read_text())
    p1 = pd.read_csv(V1 / "awesome_pieces.csv.gz")
    pc = pd.read_csv(CH / "awesome_pieces.csv.gz")
    changed = set(pd.read_csv(CH / "awesome_files.csv").dataset) | set(pc.dataset)
    nun1 = {sp: cache_nunique(sp, meta[f"n_{sp}"]) for sp in ("train", "val")}
    nunc = {sp: np.load(CH / f"awesome_{sp}_nunique.npy") for sp in ("train", "val")}
    a = p1[~p1.dataset.isin(changed)].copy(); a["card"] = piece_table(a, nun1)
    b = pc.copy(); b["card"] = piece_table(b, nunc)
    P = pd.concat([a, b], ignore_index=True)
    P = P[(P.n_train.fillna(0) + P.n_val.fillna(0)) > 0]
    P.loc[P.source == "kamp", "dataset"] = "KAMP/" + P.loc[P.source == "kamp", "dataset"]
    P["win"] = P.n_train.fillna(0) + P.n_val.fillna(0)
    ch = P.groupby(["source", "dataset", "file", "seg", "col"]).agg(card=("card", "max"), train=("n_train", "sum"),
                                                                   val=("n_val", "sum")).reset_index()
    ch["bin"] = pd.cut(ch.card, [0] + [hi for _, hi, _ in BINS], labels=[l for *_, l in BINS])
    tot_tr = ch.train.sum()
    rows = []
    for d, g in ch.groupby("dataset"):
        r = {"dataset": d, "channels": len(g), "train_windows": int(g.train.sum())}
        for *_, lab in BINS:
            x = g[g.bin == lab]
            r[f"channels_{lab}"] = len(x)
            r[f"train_windows_{lab}"] = int(x.train.sum())
            r[f"val_windows_{lab}"] = int(x.val.sum())
        rows.append(r)
    R = pd.DataFrame(rows).sort_values("train_windows_<=2", ascending=False)
    out = C.assert_outside_protected(V2 / "overlap" / "low_cardinality_channels.csv")
    R.to_csv(out, index=False)
    ch.to_csv(V2 / "overlap" / "channel_cardinality.csv.gz", index=False)
    print(f"channels {len(ch):,}  train windows {int(tot_tr):,}  (must equal the v2 training total)")
    for *_, lab in BINS:
        x = ch[ch.bin == lab]
        print(f"  distinct {lab:>5}: channels {len(x):>8,}  train windows {int(x.train.sum()):>11,} "
              f"({100 * x.train.sum() / tot_tr:5.2f}%)  val {int(x.val.sum()):>9,}  datasets {x.dataset.nunique()}")
    pd.set_option("display.width", 250)
    print(R[R["channels_<=2"] > 0][["dataset", "channels", "channels_<=2", "train_windows_<=2", "channels_3",
                                    "channels_4-5", "train_windows_4-5"]].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
