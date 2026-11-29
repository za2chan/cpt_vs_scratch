#!/usr/bin/env python
"""Stage 3 — exact-content overlap between the training/validation windows and
(a) the downstream task data, (b) the held-out / skipped Awesome folders,
(c) itself (duplicate windows within and across datasets).

Method: every pretraining window has a 64-bit content hash and a 16-value prefix key
(audit_rebuild.py). Each numeric column of a scanned file is cast to float32 (the
loader's dtype) and its prefix key is computed at EVERY offset (stride 1); offsets
whose key exists in the pretraining set are confirmed with the full 512-value hash.
This finds verbatim copies of a 512-step stretch at any alignment. It does NOT find
rescaled, resampled, re-ordered or interpolated copies, and it skips offsets whose
16-value prefix is constant (count reported).

Usage: nomax_env/bin/python -B scripts/audit_overlap.py
"""
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import audit_common as C
from audit_rebuild import RNG_R, PREFIX, win_hash

RB = C.OUT / "rebuild"


def load_index():
    """Concatenate pretraining hashes and the dataset label of every window."""
    labels, full, pre, split = [], [], [], []
    pieces = pd.read_csv(RB / "awesome_pieces.csv.gz",
                         usecols=["source", "dataset", "n_train", "n_val", "train_start", "val_start"])
    k = pieces.source == "kamp"              # v2: KAMP read by the same loader
    pieces.loc[k, "dataset"] = "KAMP/" + pieces.loc[k, "dataset"]
    for sp in ("train", "val"):
        n = len(np.load(RB / f"awesome_{sp}_hash.npy", mmap_mode="r"))
        lab = np.full(n, -1, dtype=np.int32)
        p = pieces[pieces[f"n_{sp}"] > 0]
        names = sorted(pieces.dataset.unique())
        code = {d: i for i, d in enumerate(names)}
        for d, s, k in zip(p.dataset, p[f"{sp}_start"].astype(np.int64), p[f"n_{sp}"].astype(np.int64)):
            lab[s:s + k] = code[d]
        assert (lab >= 0).all(), f"unattributed awesome {sp} windows"
        labels.append(np.array(names, dtype=object)[lab])
        full.append(np.load(RB / f"awesome_{sp}_hash.npy")); pre.append(np.load(RB / f"awesome_{sp}_prefix.npy"))
        split += [sp] * n
    if not (RB / "kamp_files.csv").exists():
        return np.concatenate(labels), np.concatenate(full), np.concatenate(pre), np.array(split)
    kf = pd.read_csv(RB / "kamp_files.csv")
    kf = kf[kf.status == "windowed"]
    for sp in ("train", "val"):
        lab = np.repeat(("KAMP/" + kf.dataset).to_numpy(), kf[f"n_{sp}"].astype(int).to_numpy())
        f = np.load(RB / f"kamp_{sp}_hash.npy"); assert len(f) == len(lab)
        labels.append(lab); full.append(f); pre.append(np.load(RB / f"kamp_{sp}_prefix.npy"))
        split += [sp] * len(f)
    return np.concatenate(labels), np.concatenate(full), np.concatenate(pre), np.array(split)


def scan_column(x32, pre_sorted, full_set_sorted):
    """Return (n_offsets, n_constant_prefix_skipped, matched offsets, matched full hashes)."""
    n = len(x32) - C.SEQ_LEN + 1
    if n <= 0:
        return 0, 0, np.zeros(0, np.int64), np.zeros(0, np.uint64)
    u = np.ascontiguousarray(x32).view(np.uint32).astype(np.uint64)
    key = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(PREFIX):
            key += u[j:j + n] * RNG_R[j]
    const = np.ones(n, dtype=bool)
    for j in range(1, PREFIX):
        const &= u[j:j + n] == u[:n]
    pos = np.searchsorted(pre_sorted, key)
    pos[pos >= len(pre_sorted)] = 0
    cand = np.flatnonzero((pre_sorted[pos] == key) & ~const)
    hits, offs = [], []
    for b in range(0, len(cand), 200_000):
        c = cand[b:b + 200_000]
        win = u[c[:, None] + np.arange(C.SEQ_LEN)].astype(np.uint32)
        f, _ = win_hash(win)
        q = np.searchsorted(full_set_sorted, f); q[q >= len(full_set_sorted)] = 0
        ok = full_set_sorted[q] == f
        hits.append(f[ok]); offs.append(c[ok])
    if not hits:
        return n, int(const.sum()), np.zeros(0, np.int64), np.zeros(0, np.uint64)
    return n, int(const.sum()), np.concatenate(offs), np.concatenate(hits)


def profile(w):
    """Information content of a 512-value stretch."""
    d = np.diff(w) != 0
    runs = np.diff(np.flatnonzero(np.r_[True, d, True]))
    return int(len(np.unique(w))), int(runs.max()), float(np.std(w.astype(np.float64)))


def read_any(fp: Path):
    if fp.suffix == ".parquet":
        return pd.read_parquet(fp)
    if fp.suffix == ".csv":
        return pd.read_csv(fp, low_memory=False)
    if fp.suffix in (".npz",):
        z = np.load(fp, allow_pickle=False)
        cols = {}
        for k in z.files:
            a = z[k]
            if a.ndim == 1:
                cols[k] = a
            elif a.ndim == 2:
                for j in range(a.shape[1]):
                    cols[f"{k}[{j}]"] = a[:, j]
            elif a.ndim == 3:   # [n, T, C] windows: flatten per window and channel
                for j in range(a.shape[2]):
                    cols[f"{k}[:,:,{j}]"] = a[:, :, j].reshape(-1)
        return cols
    return None


def numeric_columns(obj):
    if isinstance(obj, dict):
        return obj.items()
    out = []
    for c in obj.columns:
        s = obj[c]
        if s.dtype == object:
            s2 = pd.to_numeric(s, errors="coerce")
            if s2.notna().mean() < 0.5:
                continue
            s = s2
        elif not np.issubdtype(s.dtype, np.number):
            continue
        out.append((c, s.to_numpy()))
    return out


def main():
    t0 = time.time()
    out = C.assert_outside_protected(C.OUT / "overlap")
    out.mkdir(parents=True, exist_ok=True)
    labels, full, pre, split = load_index()
    pre_sorted = np.unique(pre)
    order = np.argsort(full, kind="stable")
    full_sorted = full[order]
    full_set = np.unique(full)
    print(f"pretraining windows indexed: {len(full):,}  distinct prefixes {len(pre_sorted):,}", flush=True)

    # (c) duplicates inside the pretraining windows (skipped if already computed)
    if (out / "duplicates_within_pretraining.json").exists():
        print("duplicates: reuse existing duplicates_within_pretraining.json", flush=True)
    else:
        dup_stats(full, labels, split, out)
    run_scan(out, labels, full, pre_sorted, full_sorted, order, full_set, split, t0)


def dup_stats(full, labels, split, out):
    uniq, inv, cnt = np.unique(full, return_inverse=True, return_counts=True)
    dup_mask = cnt[inv] > 1
    dup = pd.DataFrame({"h": full[dup_mask], "dataset": labels[dup_mask], "split": split[dup_mask]})
    groups = dup.groupby("h").agg(n=("dataset", "size"), datasets=("dataset", lambda s: "|".join(sorted(set(s)))),
                                  splits=("split", lambda s: "|".join(sorted(set(s)))))
    cross = groups[groups.datasets.str.contains(r"\|")]
    dup_summary = {
        "windows_total": int(len(full)), "distinct_windows": int(len(uniq)),
        "windows_in_duplicate_groups": int(dup_mask.sum()),
        "redundant_copies": int(len(full) - len(uniq)),
        "groups_spanning_train_and_val": int(groups.splits.str.contains(r"\|").sum()),
        "windows_in_train_val_spanning_groups": int(groups[groups.splits.str.contains(r"\|")].n.sum()),
        "groups_spanning_datasets": int(len(cross)),
        "by_dataset_redundant": dup.groupby("dataset").size().sort_values(ascending=False).to_dict(),
        "cross_dataset_pairs": cross.groupby("datasets").n.sum().sort_values(ascending=False).head(50).to_dict(),
        "note": "hash collisions are possible in principle (64-bit); counts are of identical float32 content",
    }
    (out / "duplicates_within_pretraining.json").write_text(json.dumps(dup_summary, indent=1, ensure_ascii=False))
    print("duplicates:", {k: v for k, v in dup_summary.items() if not isinstance(v, dict)}, flush=True)


def run_scan(out, labels, full, pre_sorted, full_sorted, order, full_set, split, t0):
    # (a)+(b) scan targets
    targets = []
    for task_dir in sorted(p for p in (C.DOWNSTREAM_DIR / t for t in ("classification", "forecasting", "anomaly_detection")) if p.exists()):
        for d in sorted(x for x in task_dir.iterdir() if x.is_dir() and not x.name.startswith("_")):
            targets.append((f"downstream/{task_dir.name}/{d.name}", d))
    # held-out benchmark folders (registry role held_out, on disk) + two never-trained tabular
    # folders as negative controls (any match there is coincidental by construction)
    reg = pd.read_csv(Path(__file__).with_name("dataset_registry.csv"), dtype=str).fillna("")
    held = reg[reg.role_decision == "held_out"].id.tolist()
    controls = ["AI4I 2020 Predictive Maintenance Dataset", "AssetOpsBench"]
    for f in held + controls:
        d = C.AWESOME_DIR / f
        if d.exists():
            kind = "heldout_folder" if f in held else "control_never_trained"
            targets.append((f"{kind}/{f}", d))

    rows, detail = [], []
    for name, d in targets:
        files = sorted(f for f in d.rglob("*") if f.is_file() and f.suffix in (".parquet", ".csv", ".npz"))
        tot_off = tot_const = 0
        matched = defaultdict(int)
        n_cols = 0
        errors = []
        for fp in files:
            try:
                obj = read_any(fp)
            except Exception as e:  # unreadable file is reported, not guessed
                errors.append(f"{fp.name}: {e}"[:200]); continue
            if obj is None:
                continue
            for c, v in numeric_columns(obj):
                x = np.asarray(v, dtype=np.float32)
                if x.ndim != 1 or len(x) < C.SEQ_LEN:
                    continue
                n_cols += 1
                n, k, offs, hits = scan_column(x, pre_sorted, full_set)
                tot_off += n; tot_const += k
                for off, h in zip(offs, hits):
                    lo, hi = np.searchsorted(full_sorted, h), np.searchsorted(full_sorted, h, side="right")
                    idxs = order[lo:hi]
                    for idx in idxs:
                        matched[(labels[idx], split[idx])] += 1
                    nu, run, sd = profile(x[off:off + C.SEQ_LEN])
                    detail.append(dict(target=name, file=str(fp.relative_to(d)), column=str(c), offset=int(off),
                                       window_hash=str(h), n_pretraining_copies=len(idxs),
                                       matched_datasets="|".join(sorted(set(labels[idxs]))),
                                       matched_splits="|".join(sorted(set(split[idxs]))),
                                       n_unique_values=nu, longest_constant_run=run, std=sd))
        dn = [r for r in detail if r["target"] == name]
        rows.append(dict(target=name, files=len(files), numeric_columns_scanned=n_cols, offsets_scanned=tot_off,
                         offsets_constant_prefix_skipped=tot_const,
                         matched_offsets=len(dn),
                         matched_distinct_pretraining_windows=len({r["window_hash"] for r in dn}),
                         matched_offsets_ge_32_unique_values=sum(r["n_unique_values"] >= 32 for r in dn),
                         matched_pretraining_windows=int(sum(matched.values())),
                         matched_by_dataset=json.dumps({f"{a}[{b}]": n for (a, b), n in matched.items()}, ensure_ascii=False),
                         errors=" | ".join(errors)))
        print(f"  {name}: files={len(files)} cols={n_cols} offsets={tot_off:,} matched_offsets={len(dn)} "
              f"distinct_windows={len({r['window_hash'] for r in dn})} ge32unique={sum(r['n_unique_values'] >= 32 for r in dn)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(out / "overlap_scan.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "overlap_matches_detail.csv.gz", index=False)
    # pretraining windows whose first 16 values are identical cannot be found by this scan
    if os.environ.get("AUDIT_V2") == "1":
        (out / "overlap_meta.json").write_text(json.dumps({"pretraining_windows_indexed": int(len(full)),
            "pretraining_windows_with_constant_16_prefix_not_detectable": "see outputs/overlap (unchanged datasets); changed datasets unverified",
            "seconds": round(time.time() - t0)}, indent=1))
        return
    meta = json.loads((C.CACHE_DIR / "cache_config.json").read_text())
    blind = {}
    for sp, n in (("train", meta["n_train"]), ("val", meta["n_val"])):
        mm = np.memmap(C.CACHE_DIR / f"{sp}_windows.bin", dtype="float32", mode="r", shape=(n, C.SEQ_LEN))
        k = 0
        for b in range(0, n, 500_000):
            head = np.asarray(mm[b:b + 500_000, :PREFIX]).view(np.uint32)
            k += int((head == head[:, :1]).all(axis=1).sum())
        blind[f"awesome_{sp}"] = k
    blind["kamp"] = "unverified (KAMP windows are not stored)"
    (out / "overlap_meta.json").write_text(json.dumps({
        "pretraining_windows_indexed": int(len(full)),
        "pretraining_windows_with_constant_16_prefix_not_detectable": blind,
        "seconds": round(time.time() - t0)}, indent=1))


if __name__ == "__main__":
    main()
