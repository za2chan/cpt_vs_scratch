#!/usr/bin/env python
"""Stage 3 — exact-content overlap of downstream raw records with the R/M/B windows.

Same method as corpus_audit_final_post/scripts/audit_overlap.py: every numeric 1-D
field of a downstream file is cast to float32 and a 16-value prefix key is computed at
EVERY offset; prefix hits are confirmed with the full 512-value hash. Finds verbatim
512-step copies at any alignment (not rescaled / resampled / rounded copies).

Targets:
  McMaster Tesla 2170 raw (all .mat and .csv, incl. characterization + CC-CV charge files)
  Turning Chatter downstream parquet + held-out Awesome folder
  (Paderborn raw is not on this server -> not scannable)
Index: all windows of outputs/index/*.parquet (R, M and B).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RNG_R = (np.random.default_rng(20261028).integers(1, 2**63, size=512, dtype=np.uint64) | np.uint64(1))
PREFIX, L = 16, 512
TARGETS = {
    "McMaster_Tesla2170_raw": Path("/mnt/workspace/jaechan_lee/data/mcmaster_tesla2170/raw"),
    "Turning_Chatter_downstream": Path("/mnt/data/MFM_data/downstream_task/classification/Turning_Chatter"),
    "Turning_Chatter_heldout_folder": Path("/mnt/data/MFM_data/awesome_industrial_dataset/Turning Dataset for Chatter Diagnosis"),
}


def full_hash(u32):
    x = u32.astype(np.uint64)
    with np.errstate(over="ignore"):
        return (x * RNG_R).sum(axis=1, dtype=np.uint64)


def scan(x32, pre_sorted, full_sorted):
    n = len(x32) - L + 1
    if n <= 0:
        return 0, 0, []
    u = np.ascontiguousarray(x32).view(np.uint32).astype(np.uint64)
    key = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(PREFIX):
            key += u[j:j + n] * RNG_R[j]
    const = np.ones(n, dtype=bool)
    for j in range(1, PREFIX):
        const &= u[j:j + n] == u[:n]
    pos = np.searchsorted(pre_sorted, key); pos[pos >= len(pre_sorted)] = 0
    cand = np.flatnonzero((pre_sorted[pos] == key) & ~const)
    hits = []
    for b in range(0, len(cand), 100_000):
        c = cand[b:b + 100_000]
        f = full_hash(u[c[:, None] + np.arange(L)].astype(np.uint32))
        q = np.searchsorted(full_sorted, f); q[q >= len(full_sorted)] = 0
        ok = full_sorted[q] == f
        hits += [(int(o), int(h)) for o, h in zip(c[ok], f[ok])]
    return n, int(const.sum()), hits


def mat_fields(fp):
    import scipy.io as sio
    try:
        m = sio.loadmat(fp, squeeze_me=True, struct_as_record=False)
    except NotImplementedError:          # v7.3
        import h5py
        out = {}
        with h5py.File(fp, "r") as h:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu":
                    out[name] = np.asarray(obj).ravel()
            h.visititems(visit)
        return out
    out = {}
    for k, v in m.items():
        if k.startswith("__"):
            continue
        if hasattr(v, "_fieldnames"):
            for f in v._fieldnames:
                a = np.asarray(getattr(v, f))
                if a.dtype.kind in "fiu" and a.ndim == 1:
                    out[f"{k}.{f}"] = a
        else:
            a = np.asarray(v)
            if a.dtype.kind in "fiu" and a.ndim == 1:
                out[k] = a
    return out


def table_fields(fp):
    df = pd.read_parquet(fp) if fp.suffix == ".parquet" else pd.read_csv(fp, low_memory=False)
    out = {}
    for c in df.columns:
        s = df[c]
        if s.dtype == object:
            s = pd.to_numeric(s, errors="coerce")
            if s.notna().mean() < 0.5:
                continue
        elif not np.issubdtype(s.dtype, np.number):
            continue
        out[str(c)] = s.to_numpy(dtype=np.float64)
    return out


def main():
    idx = pd.concat([pd.read_parquet(p, columns=["dataset", "hash", "prefix"])
                     for p in sorted((HERE / "outputs" / "index").glob("*.parquet"))])
    pre_sorted = np.unique(idx.prefix.to_numpy(np.uint64))
    full_sorted = np.unique(idx.hash.to_numpy(np.uint64))
    h2d = idx.drop_duplicates("hash").set_index("hash")["dataset"]
    print(f"index windows {len(idx):,}, distinct prefixes {len(pre_sorted):,}", flush=True)
    rows, detail = [], []
    for name, root in TARGETS.items():
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".mat", ".csv", ".parquet"))
        n_off = n_const = n_cols = 0
        errors = []
        for fp in files:
            try:
                fields = mat_fields(fp) if fp.suffix == ".mat" else table_fields(fp)
            except Exception as e:  # report, do not hide
                errors.append(f"{fp.relative_to(root)}: {e!r}"); continue
            for col, a in fields.items():
                a = np.asarray(a, dtype=np.float64)
                if a.size < L:
                    continue
                n_cols += 1
                x32 = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                n, c, hits = scan(x32, pre_sorted, full_sorted)
                n_off += n; n_const += c
                for off, h in hits:
                    detail.append(dict(target=name, file=str(fp.relative_to(root)), column=col, offset=off,
                                       pretrain_dataset=h2d.get(np.uint64(h), "?"), pretrain_hash=str(h)))
        hits_t = [d for d in detail if d["target"] == name]
        rows.append(dict(target=name, files=len(files), numeric_fields_scanned=n_cols, offsets_scanned=n_off,
                         offsets_constant_prefix_skipped=n_const, matched_offsets=len(hits_t),
                         matched_by_dataset=json.dumps(pd.Series([d["pretrain_dataset"] for d in hits_t]).value_counts().to_dict()),
                         read_errors=len(errors), read_error_examples=" ; ".join(errors[:5])))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "outputs" / "downstream_overlap.csv", index=False)
    pd.DataFrame(detail, columns=["target", "file", "column", "offset", "pretrain_dataset", "pretrain_hash"]).to_csv(
        HERE / "outputs" / "downstream_overlap_detail.csv", index=False)


if __name__ == "__main__":
    main()
