#!/usr/bin/env python3
"""
Parallel Q2-protocol (10x5-fold StratifiedGroupKFold, Nested CV L2 LR, chunk_fw Macro-F1)
evaluation for remaining 65-domain MOMENT-1-Small checkpoints (A1 & A2, lr=1e-3, seeds 0/1/2, N=2k..128k).
No nested multiprocessing (each worker runs n_jobs=1, OMP/MKL/OPENBLAS=1).

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /mnt/workspace/jaechan_lee/project/cu128_env/bin/python -u \
  /mnt/workspace/jaechan_lee/project/turning_chatter_eval/scripts/run_q1_q2proto_parallel.py [MAX_WORKERS]
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

PRJ = Path("/mnt/workspace/jaechan_lee/project")
TC = PRJ / "turning_chatter_eval"
OUT = TC / "results/q1_on_q2_protocol"
EMB_DIR = OUT / "emb_cache"
OOF_DIR = OUT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)

BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
U = pd.read_csv(TC / "data/units.csv")
y = U.y.to_numpy()
g = U.exp.to_numpy()
files = U.file.unique()
fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
cnt = np.bincount(fidx)
w_fw = 1.0 / cnt[fidx]


def f1_fw(yt, yp):
    out = []
    for k_c in range(3):
        tp = (w_fw * ((yt == k_c) & (yp == k_c))).sum()
        fp = (w_fw * ((yt != k_c) & (yp == k_c))).sum()
        fn = (w_fw * ((yt == k_c) & (yp != k_c))).sum()
        out.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(out))


def eval_one(key: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path.insert(0, str(PRJ / "downstream_pilots"))
    from common_eval import nested_cv

    t0 = time.time()
    E = np.load(EMB_DIR / f"{key}.npz")["emb"]
    probs = []
    for r in range(10):
        fo = U[f"fold_r{r}"].to_numpy()
        outer = dict(zip(g, fo))
        _, prob, _, _ = nested_cv({"emb": E}, y, g, outer, k_inner=4, inner_seed=42, n_jobs=1)
        probs.append(prob["emb"])

    f_oof = OOF_DIR / f"emb__{key}.npz"
    tmp = f_oof.with_name(f_oof.name + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, prob=np.stack(probs))
    os.replace(tmp, f_oof)
    fw = float(np.mean([f1_fw(y, q.argmax(1)) for q in probs]))
    return key, fw, time.time() - t0


def summarize():
    # A0 baseline from N000000
    a0_p = np.load(OOF_DIR / "emb__A1_s0_lr1e-3@N000000.npz")["prob"]
    a0_fw = float(np.mean([f1_fw(y, q.argmax(1)) for q in a0_p]))

    rows = []
    for arm in ("A1", "A2"):
        for s in (0, 1, 2):
            for n in BUDGETS:
                k = f"{arm}_s{s}_lr1e-3@N{n:06d}"
                f_oof = OOF_DIR / f"emb__{k}.npz"
                if not f_oof.exists():
                    continue
                P = np.load(f_oof)["prob"]
                reps = np.array([f1_fw(y, q.argmax(1)) for q in P])
                rows.append(dict(
                    arm=arm, seed=s, N=n, key=k,
                    chunk_fw_mean=float(reps.mean()),
                    chunk_fw_rep_sd=float(reps.std(ddof=1)),
                ))
    df = pd.DataFrame(rows).sort_values(["arm", "N", "seed"])
    df.to_csv(OUT / "q1_lr1e3_3seed_per_seed.csv", index=False)

    agg = df.groupby(["arm", "N"]).agg(
        n_seeds=("seed", "count"),
        mean=("chunk_fw_mean", "mean"),
        sd=("chunk_fw_mean", lambda x: float(x.std(ddof=1)) if len(x) > 1 else np.nan),
    ).reset_index()
    agg["vs_A0"] = agg["mean"] - a0_fw
    agg["bsf"] = agg.groupby("arm")["mean"].cummax()
    agg["bsf_vs_A0"] = agg["bsf"] - a0_fw
    agg.to_csv(OUT / "q1_lr1e3_3seed_summary.csv", index=False)

    print(f"\n=== 65-Domain Small Turning Chatter (Q2 Protocol, 3 Seeds) | Vanilla A0 = {a0_fw:.4f} ===")
    print(agg.round(4).to_string(index=False))


def main():
    max_workers = int(sys.argv[1]) if len(sys.argv) > 1 else min(28, os.cpu_count() or 8)
    keys = []
    for arm in ("A1", "A2"):
        for s in (0, 1, 2):
            for n in BUDGETS:
                k = f"{arm}_s{s}_lr1e-3@N{n:06d}"
                if (EMB_DIR / f"{k}.npz").exists() and not (OOF_DIR / f"emb__{k}.npz").exists():
                    keys.append(k)
    print(f"Pending checkpoints: {len(keys)} | max_workers={max_workers} (n_jobs=1 each)", flush=True)
    if keys:
        t_all = time.time()
        with ProcessPoolExecutor(max_workers=min(max_workers, len(keys))) as ex:
            futs = [ex.submit(eval_one, k) for k in keys]
            done = 0
            for f in as_completed(futs):
                done += 1
                k, fw, sec = f.result()
                print(f"[{done:2d}/{len(keys)}] {k}: chunk_fw={fw:.4f} ({sec:.1f}s)", flush=True)
        print(f"Finished {len(keys)} checkpoints in {time.time() - t_all:.1f}s", flush=True)
    summarize()


if __name__ == "__main__":
    main()
