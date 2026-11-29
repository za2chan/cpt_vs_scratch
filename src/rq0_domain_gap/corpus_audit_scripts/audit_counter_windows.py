#!/usr/bin/env python
"""Stage 3c — windows that look like index / time / counter channels.

Counts, per dataset and split, windows whose 511 successive differences are
  * all equal and non-zero   → arithmetic counter (row index, sample number, …)
  * all > 0 or all < 0       → strictly monotonic ramp (elapsed time, cumulative counter, …)
Awesome windows are read from the cache memmap (mode="r"); KAMP windows are rebuilt in
memory with the run's KAMP loader (no cache exists, nothing is written).
These are content heuristics: a monotonic physical signal is also counted as a ramp.

Usage: nomax_env/bin/python -B scripts/audit_counter_windows.py
"""
import json

import numpy as np
import pandas as pd

import audit_common as C
from audit_overlap import load_index

ad, kd = C.import_training_code()


def classify(block):
    d = np.diff(block.astype(np.float64), axis=1)
    arith = (d == d[:, :1]).all(axis=1) & (d[:, 0] != 0)
    mono = (d > 0).all(axis=1) | (d < 0).all(axis=1)
    return arith, mono


def main():
    out = C.assert_outside_protected(C.OUT / "overlap")
    labels, full, pre, split = load_index()
    meta = json.loads((C.CACHE_DIR / "cache_config.json").read_text())
    n_at, n_av = meta["n_train"], meta["n_val"]
    rows = []
    off = 0
    for sp, n in (("train", n_at), ("val", n_av)):
        mm = np.memmap(C.CACHE_DIR / f"{sp}_windows.bin", dtype="float32", mode="r", shape=(n, C.SEQ_LEN))
        lab = labels[off:off + n]
        a_all = np.zeros(n, bool); m_all = np.zeros(n, bool)
        for b in range(0, n, 200_000):
            a, m = classify(np.asarray(mm[b:b + 200_000]))
            a_all[b:b + len(a)] = a; m_all[b:b + len(m)] = m
        df = pd.DataFrame({"dataset": lab, "arith": a_all, "mono": m_all})
        g = df.groupby("dataset").agg(windows=("arith", "size"), arithmetic_counter=("arith", "sum"), monotonic_ramp=("mono", "sum"))
        g["split"] = sp
        rows.append(g.reset_index())
        off += n
        print(sp, "awesome done", flush=True)

    # KAMP: rebuild in memory with the run's loader (no cache, verbose off)
    paths = kd.get_kamp_file_paths(data_dir=str(C.KAMP_DIR), min_rows=C.MIN_ROWS)
    kf = pd.read_csv(C.OUT / "rebuild" / "kamp_files.csv")
    kf = kf[kf.status == "windowed"]
    ds = kd.KAMP_Univariate_Dataset(file_paths=paths, seq_len=C.SEQ_LEN, stride=C.STRIDE, min_file_rows=C.MIN_ROWS,
                                    verbose=False, max_missing_rate=C.MAX_MISSING, val_split=C.VAL_SPLIT)
    for sp, samples in (("train", ds.train_samples), ("val", ds.val_samples)):
        lab = np.repeat(("KAMP/" + kf.dataset).to_numpy(), kf[f"n_{sp}"].astype(int).to_numpy())
        assert len(lab) == len(samples), (sp, len(lab), len(samples))
        blk = np.stack(samples)
        a, m = classify(blk)
        df = pd.DataFrame({"dataset": lab, "arith": a, "mono": m})
        g = df.groupby("dataset").agg(windows=("arith", "size"), arithmetic_counter=("arith", "sum"), monotonic_ramp=("mono", "sum"))
        g["split"] = sp
        rows.append(g.reset_index())
    R = pd.concat(rows)
    R.to_csv(out / "counter_like_windows.csv", index=False)
    T = R.groupby("dataset")[["windows", "arithmetic_counter", "monotonic_ramp"]].sum()
    T = T[(T.arithmetic_counter > 0) | (T.monotonic_ramp > 0)].sort_values("monotonic_ramp", ascending=False)
    print(T.to_string())
    print("TOTAL", R[["windows", "arithmetic_counter", "monotonic_ramp"]].sum().to_dict())


if __name__ == "__main__":
    main()
