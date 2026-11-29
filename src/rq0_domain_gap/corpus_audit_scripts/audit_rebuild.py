#!/usr/bin/env python
"""Stage 2 — read-only instrumented rebuild of the final_post training corpus.

What it does
  * Imports the run's loader code (final_retrain/mfm, no bytecode written).
  * Rebuilds the Awesome + post_awesome windows with cache_dir=None, so the loader's
    _try_load_cache/_save_cache paths are never entered. Every window the loader would
    append is compared bit-for-bit, in order, with the existing cache memmap
    (opened mode="r"), and attributed to (dataset, file, segment, column piece).
  * Rebuilds the KAMP windows (KAMP is not cached; it was rebuilt from parquet in every
    run) and compares per-file train/val counts with the run's preflight log.
  * Records per-piece counts, padding, interpolated / edge-filled positions, removed
    windows and columns by stage, and a 64-bit content hash per window
    (for duplicate and downstream-overlap checks).

Loader functions that are re-implemented here for instrumentation
(_df_to_numeric_array, _df_to_transposed_array, _add_segment_windows,
_add_padded_windows, KAMP _build_samples) are copies of the run code with counters
added; the bit-exact match against the cache is the check that they behave identically.

Usage:  nomax_env/bin/python -B scripts/audit_rebuild.py [--skip-kamp] [--skip-awesome]
"""
import argparse
import csv
import gzip
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import audit_common as C

ad, kd = C.import_training_code()

RNG_R = (np.random.default_rng(20261028).integers(1, 2**63, size=C.SEQ_LEN, dtype=np.uint64) | np.uint64(1))
PREFIX = 16


def win_nunique(block_u32: np.ndarray, cap: int = 64) -> np.ndarray:
    """Distinct values per window (exact up to `cap`, larger values clipped to cap)."""
    srt = np.sort(block_u32, axis=1)
    n = 1 + (np.diff(srt, axis=1) != 0).sum(axis=1)
    return np.minimum(n, cap).astype(np.uint8)


def win_hash(block_u32: np.ndarray):
    """64-bit content hash (wrapping dot product) and 16-value prefix key of windows [n, 512]."""
    x = block_u32.astype(np.uint64)
    with np.errstate(over="ignore"):
        pre = (x[:, :PREFIX] * RNG_R[:PREFIX]).sum(axis=1, dtype=np.uint64)
        full = pre + (x[:, PREFIX:] * RNG_R[PREFIX:]).sum(axis=1, dtype=np.uint64)
    return full, pre


def stream_hashes(s):
    """(full, prefix) hashes of every window appended to a CacheStream."""
    if s.mm is not None:
        return s.full[:s.n], s.pre[:s.n]
    f = s.__dict__.get("_f"); p = s.__dict__.get("_p")
    return (np.concatenate(f), np.concatenate(p)) if f else (np.zeros(0, np.uint64), np.zeros(0, np.uint64))


class CacheStream:
    """List stand-in: compares appended windows with the cache memmap instead of storing them."""

    def __init__(self, mm, name):
        self.mm, self.name, self.n = mm, name, 0
        self.cap = 0 if mm is None else len(mm)
        self.mismatch = 0
        self.overflow = 0
        self.first_mismatch = None
        self.full = np.zeros(max(self.cap, 1), dtype=np.uint64)
        self.pre = np.zeros(max(self.cap, 1), dtype=np.uint64)

    def __len__(self):
        return self.n

    def append(self, w):
        self.extend([w])

    def extend(self, ws):
        k = len(ws)
        if k == 0:
            return
        block = np.ascontiguousarray(np.stack(ws).astype(np.float32, copy=False)).view(np.uint32)
        if self.mm is None:          # no cache to compare with (v2 corpus): keep hashes only
            f, p = win_hash(block)
            self.__dict__.setdefault("_f", []).append(f)
            self.__dict__.setdefault("_p", []).append(p)
            self.__dict__.setdefault("_u", []).append(win_nunique(block))
            self.n += k
            return
        lo, hi = self.n, min(self.n + k, self.cap)
        m = hi - lo
        if m < k:
            self.overflow += k - m
        if m > 0:
            ref = np.asarray(self.mm[lo:hi]).view(np.uint32)
            bad = ~(block[:m] == ref).all(axis=1)
            nb = int(bad.sum())
            if nb:
                self.mismatch += nb
                if self.first_mismatch is None:
                    self.first_mismatch = lo + int(np.flatnonzero(bad)[0])
            f, p = win_hash(block[:m])
            self.full[lo:hi], self.pre[lo:hi] = f, p
        self.n += k


# ── instrumented copies of the array-building helpers ───────────────────────────
# index-like column rule of the imported loader (v5 adds blank names); v4 rule otherwise
_index_like = getattr(ad, "_is_index_like",
                      lambda c: str(c).lower().startswith("unnamed") or str(c).lower() == "index")

# binary-column rule of the imported loader (v5); None for the run's loader (v4)
FLAG_MAX = getattr(ad, "MAX_FLAG_VALUES", None)

# text-to-number rule of the imported loader (v6 strips brackets); plain to_numeric otherwise
_to_num = getattr(ad, "_to_numeric_text", lambda s: pd.to_numeric(s, errors="coerce"))

REG = {}            # id(arr) -> info (only for non-empty arrays; see audit_report.md)
EMPTY = defaultdict(int)
COLDROP = defaultdict(lambda: defaultdict(set))   # dataset -> reason -> column names (capped)
CTX = {"dataset": None}


def _note(reason, cols):
    d = COLDROP[CTX["dataset"]][reason]
    for c in cols:
        if len(d) < 60:
            d.add(str(c))


def _fill_codes(na: np.ndarray, long_gap: np.ndarray) -> np.ndarray:
    """0 observed, 1 interior short gap (linear interpolation), 2 leading/trailing short gap
    (edge extension), 3 long gap left as NaN."""
    code = np.zeros(na.shape, dtype=np.uint8)
    if not na.any():
        return code
    code[na] = 1
    for j in np.flatnonzero(na.any(axis=0)):
        obs = np.flatnonzero(~na[:, j])
        if len(obs) == 0:
            continue
        code[: obs[0], j][na[: obs[0], j]] = 2
        code[obs[-1] + 1:, j][na[obs[-1] + 1:, j]] = 2
    code[long_gap] = 3
    return code


def df_to_numeric_array(df, max_missing_rate=0.3):
    stats = {"strategy": "numeric"}
    num_df = df.select_dtypes(include="number").copy()
    nonnum = [c for c in df.columns if c not in num_df.columns]
    conv = []
    for col in df.select_dtypes(include="object").columns:
        converted = _to_num(df[col])
        if converted.notna().mean() >= 0.5:
            num_df[col] = converted
            conv.append(col)
    _note("non_numeric", [c for c in nonnum if c not in conv])
    stats["object_converted"] = len(conv)
    if num_df.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    drop = [c for c in num_df.columns if _index_like(c)]
    _note("index_like", drop)
    if drop:
        num_df.drop(columns=drop, inplace=True)
    if num_df.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    allnan = [c for c in num_df.columns if num_df[c].isna().all()]
    _note("all_nan", allnan)
    num_df.dropna(axis=1, how="all", inplace=True)
    miss = num_df.isnull().mean()
    hm = list(miss[miss >= max_missing_rate].index)
    _note("missing_ge_0.3", hm)
    num_df.drop(columns=hm, inplace=True)
    stats.update(cols_allnan=len(allnan), cols_highmiss=len(hm))
    if num_df.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    na_before = num_df.isna()
    long_gap = ad._long_nan_mask(num_df, ad.LONG_NAN_GAP)
    n_distinct = num_df.nunique(dropna=True)
    num_df = num_df.interpolate(method="linear", limit_direction="both")
    num_df = num_df.ffill().bfill()
    resid = [c for c in num_df.columns if num_df[c].isna().any()]
    num_df.dropna(axis=1, how="any", inplace=True)
    stats["cols_residual_nan"] = len(resid)
    if num_df.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    col_std = num_df.std()
    const = list(col_std[col_std < 1e-6].index)
    _note("column_std_lt_1e-6", const)
    num_df.drop(columns=const, inplace=True)
    stats["cols_const"] = len(const)
    if FLAG_MAX is not None:                       # v5 loader: binary columns dropped
        flags = [c for c in num_df.columns if n_distinct[c] <= FLAG_MAX]
        _note("binary_column", flags)
        num_df.drop(columns=flags, inplace=True)
    if num_df.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    arr = num_df.values.astype(np.float32)
    lg = np.zeros(arr.shape, dtype=bool)
    if long_gap is not None:
        lg = long_gap[num_df.columns].to_numpy()
        arr[lg] = np.nan
    stats["fill"] = _fill_codes(na_before[num_df.columns].to_numpy(), lg)
    REG[id(arr)] = stats
    return arr


def df_to_transposed_array(df, max_missing_rate=0.3):
    stats = {"strategy": "transpose"}
    num_df = df.select_dtypes(include="number").copy()
    for col in df.select_dtypes(include="object").columns:
        converted = _to_num(df[col])
        if converted.notna().mean() >= 0.5:
            num_df[col] = converted
    if num_df.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    drop = [c for c in num_df.columns if _index_like(c)]
    if drop:
        num_df.drop(columns=drop, inplace=True)
    if num_df.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    arr_T = num_df.values.T.astype(np.float32)
    df_t = pd.DataFrame(arr_T)
    df_t.dropna(axis=1, how="all", inplace=True)
    miss = df_t.isnull().mean()
    df_t.drop(columns=miss[miss >= max_missing_rate].index, inplace=True)
    if df_t.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    na_before = df_t.isna()
    n_distinct = df_t.nunique(dropna=True)
    lg_t = ad._long_nan_mask(df_t, ad.LONG_NAN_GAP) if FLAG_MAX is not None else None   # v5: long-gap cut on T path
    df_t = df_t.interpolate(method="linear", limit_direction="both")
    df_t = df_t.ffill().bfill()
    df_t.dropna(axis=1, how="any", inplace=True)
    if df_t.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    col_std = df_t.std()
    df_t.drop(columns=col_std[col_std < 1e-6].index, inplace=True)
    if FLAG_MAX is not None:
        df_t.drop(columns=[c for c in df_t.columns if n_distinct[c] <= FLAG_MAX], inplace=True)
    if df_t.empty:
        EMPTY[CTX["dataset"]] += 1
        return np.empty((0, 0), dtype=np.float32)
    arr = df_t.values.astype(np.float32)
    lg = np.zeros(arr.shape, dtype=bool)
    if lg_t is not None:
        lg = lg_t[df_t.columns].to_numpy()
        arr[lg] = np.nan
    # v4 (run code): no long-gap cut on this path; v5: same cut as the numeric path
    stats["fill"] = _fill_codes(na_before[df_t.columns].to_numpy(), lg)
    REG[id(arr)] = stats
    return arr


_orig_apply_excl = ad._apply_domain_exclusions
_orig_drop_cols = ad._drop_cols


def apply_domain_exclusions(df, domain):
    kept = _orig_apply_excl(df, domain)
    _note("config_exclude", [c for c in df.columns if c not in kept.columns])
    return kept


def drop_cols(df, exclude_cols):
    out = _orig_drop_cols(df, exclude_cols)
    _note("split_key_or_segment_exclude", [c for c in df.columns if c not in out.columns])
    return out


ad._df_to_numeric_array = df_to_numeric_array
ad._df_to_transposed_array = df_to_transposed_array
ad._apply_domain_exclusions = apply_domain_exclusions
ad._drop_cols = drop_cols

PIECE_FIELDS = ["source", "dataset", "file", "seg", "seg_rows", "seg_cols", "col", "piece_start", "piece_end",
                "status", "padded_len", "cand_windows", "drop_nonfinite", "drop_lowstd", "kept",
                "n_train", "n_val", "train_start", "val_start", "remainder_rows",
                "interp_train", "edge_train", "interp_val", "edge_val", "inf_replaced", "edge_pad_windows"]


class AuditAwesome(ad.AwesomePretrain_Dataset):
    """Same loader, cache disabled, appends go to CacheStream, bookkeeping added."""

    def __init__(self, out_csv, train_mm, val_mm, **kw):
        self._out = gzip.open(out_csv, "wt", newline="")
        self._w = csv.DictWriter(self._out, fieldnames=PIECE_FIELDS)
        self._w.writeheader()
        self._train_mm, self._val_mm = train_mm, val_mm
        self.file_rows = []
        self.seg_rows = []
        super().__init__(cache_dir=None, verbose=False, **kw)
        self._out.close()

    ONLY = None   # smoke test: restrict to these domains (cache comparison then meaningless)

    def _build(self):
        self.train_samples = CacheStream(self._train_mm, "train")
        self.val_samples = CacheStream(self._val_mm, "val")
        if self.ONLY:
            for root in [self.awesome_data_dir] + self.extra_data_dirs:
                for d in sorted(root.iterdir()):
                    if d.is_dir() and d.name in self.ONLY and d.name not in ad.SKIP_DOMAINS:
                        self._process_domain_dir(d.name, d)
            return
        super()._build()

    def _process_domain_dir(self, domain, domain_dir):
        CTX["dataset"] = domain
        self._src = {C.POST_DIR: "post_awesome", C.KAMP_DIR: "kamp"}.get(domain_dir.parent, "awesome")
        t0 = time.time()
        super()._process_domain_dir(domain, domain_dir)
        print(f"  {domain}: train so far {len(self.train_samples):,} val {len(self.val_samples):,} "
              f"({time.time() - t0:.0f}s)", flush=True)

    def _process_file(self, fp, domain, cfg, max_windows, use_transpose=False):
        REG.clear()
        self._file = str(fp.relative_to(self._root_of(fp) / domain))
        self._seg = 0
        tr0, va0 = len(self.train_samples), len(self.val_samples)
        e0 = EMPTY[domain]
        n = super()._process_file(fp, domain, cfg, max_windows, use_transpose)
        # arrays registered but never windowed = segments dropped for length / width
        dropped = list(REG.values())
        for st in dropped:
            self.seg_rows.append(dict(source=self._src, dataset=domain, file=self._file, seg=-1,
                                      rows=st["fill"].shape[0], cols=st["fill"].shape[1],
                                      status="dropped_short_segment"))
        REG.clear()
        self.file_rows.append(dict(source=self._src, dataset=domain, file=self._file,
                                   size_bytes=fp.stat().st_size,
                                   n_train=len(self.train_samples) - tr0, n_val=len(self.val_samples) - va0,
                                   segments_windowed=self._seg, segments_dropped_short=len(dropped),
                                   segments_empty=EMPTY[domain] - e0))
        return n

    def _root_of(self, fp):
        for r in [self.awesome_data_dir] + self.extra_data_dirs:
            if r in fp.parents:
                return r
        raise ValueError(fp)

    def _row(self, **kw):
        base = dict(source=self._src, dataset=CTX["dataset"], file=self._file, seg=self._seg)
        base.update(kw)
        self._w.writerow(base)

    def _add_padded_windows(self, arr, max_windows):
        st = REG.pop(id(arr), None)
        T, F = arr.shape
        fill = st["fill"] if st else np.zeros(arr.shape, np.uint8)
        self.seg_rows.append(dict(source=self._src, dataset=CTX["dataset"], file=self._file, seg=self._seg,
                                  rows=T, cols=F, status="padded"))
        n_added = 0
        for col_idx in range(F):
            r = dict(seg_rows=T, seg_cols=F, col=col_idx, piece_start=0, piece_end=T, padded_len=self.seq_len - T,
                     cand_windows=1, drop_nonfinite=0, drop_lowstd=0, kept=0, n_train=0, n_val=0)
            if np.isnan(arr[:, col_idx]).any():
                self.gap_pieces_dropped += 1
                self._row(status="padded_dropped_nan", **r)
                continue
            raw = arr[:, col_idx]
            inf = int(np.isinf(raw).sum())
            obs = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                obs_std = obs.std()
            if not np.isfinite(obs_std):
                self.nonfinite_dropped += 1
                self._row(status="padded", **{**r, "drop_nonfinite": 1})
                continue
            if obs_std < self.min_series_std:
                self._row(status="padded", **{**r, "drop_lowstd": 1})
                continue
            win = np.zeros(self.seq_len, dtype=np.float32)
            win[self.seq_len - T:] = obs
            idx = len(self.train_samples)
            self.train_pad[idx] = T
            self.train_samples.append(win)
            n_added += 1
            fc = fill[:, col_idx]
            self._row(status="padded", **{**r, "kept": 1, "n_train": 1, "train_start": idx,
                                          "interp_train": int((fc == 1).sum()), "edge_train": int((fc == 2).sum()),
                                          "inf_replaced": inf})
        self._seg += 1
        return n_added

    def _add_segment_windows(self, arr, max_windows):
        T, F = arr.shape
        if T < self.seq_len:
            return self._add_padded_windows(arr, max_windows)
        st = REG.pop(id(arr), None)
        fill = st["fill"] if st else np.zeros(arr.shape, np.uint8)
        self.seg_rows.append(dict(source=self._src, dataset=CTX["dataset"], file=self._file, seg=self._seg,
                                  rows=T, cols=F, status="windowed"))
        n_train_added = 0
        for col_idx, a, b in ((c, a, b) for c in range(F) for a, b in ad._finite_pieces(arr[:, c])):
            col = arr[a:b, col_idx]
            r = dict(seg_rows=T, seg_cols=F, col=col_idx, piece_start=int(a), piece_end=int(b), padded_len=0)
            if b - a < T:
                self.gap_pieces += 1
                if b - a < self.min_rows:
                    self.gap_pieces_dropped += 1
                    self._row(status="gap_piece_dropped_short", **r)
                    continue
            n_wins = max(1, (len(col) - self.seq_len) // self.stride + 1)
            col_windows, starts = [], []
            d_nf = d_ls = inf = edge_pad = 0
            for w_idx in range(n_wins):
                start = w_idx * self.stride
                end = start + self.seq_len
                if end > len(col):
                    edge_pad += 1
                    win = col[start:]
                    win = np.pad(win, (0, self.seq_len - len(win)), mode="edge")
                else:
                    win = col[start:end].copy()
                ninf = int(np.isinf(win).sum())
                win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
                with np.errstate(over="ignore", invalid="ignore"):
                    win_std = win.astype(np.float32).std()
                if not np.isfinite(win_std):
                    self.nonfinite_dropped += 1
                    d_nf += 1
                    continue
                if win_std < self.min_series_std:
                    d_ls += 1
                    continue
                inf += ninf
                col_windows.append(win.astype(np.float32))
                starts.append(a + start)
            n_w = len(col_windows)
            r.update(cand_windows=n_wins, drop_nonfinite=d_nf, drop_lowstd=d_ls, kept=n_w,
                     remainder_rows=int(len(col) - n_wins * self.stride - (self.seq_len - self.stride))
                     if len(col) >= self.seq_len else 0,
                     inf_replaced=inf, edge_pad_windows=edge_pad)
            if n_w == 0:
                self._row(status="windowed", n_train=0, n_val=0, **r)
                continue
            fc = fill[:, col_idx]

            def _cnt(ss):
                i1 = e1 = 0
                for s in ss:
                    seg = fc[s:s + self.seq_len]
                    i1 += int((seg == 1).sum())
                    e1 += int((seg == 2).sum())
                return i1, e1

            tr_idx = len(self.train_samples)
            va_idx = len(self.val_samples)
            if self.val_split > 0 and n_w >= (2 + self._boundary_skip):
                n_val = max(1, int(n_w * self.val_split))
                n_train = n_w - n_val - self._boundary_skip
                if n_train > 0:
                    self.train_samples.extend(col_windows[:n_train])
                    self.val_samples.extend(col_windows[n_train + self._boundary_skip:])
                    n_train_added += n_train
                    it, et = _cnt(starts[:n_train])
                    iv, ev = _cnt(starts[n_train + self._boundary_skip:])
                    self._row(status="windowed", n_train=n_train, n_val=n_w - n_train - self._boundary_skip,
                              train_start=tr_idx, val_start=va_idx, interp_train=it, edge_train=et,
                              interp_val=iv, edge_val=ev, **r)
                    continue
            self.train_samples.extend(col_windows)
            n_train_added += n_w
            it, et = _cnt(starts)
            self._row(status="windowed", n_train=n_w, n_val=0, train_start=tr_idx,
                      interp_train=it, edge_train=et, **r)
        self._seg += 1
        return n_train_added


# ── KAMP ────────────────────────────────────────────────────────────────────────
def kamp_preprocess(df, max_missing_rate):
    """Copy of kamp_dataset._preprocess_df plus fill codes."""
    st = {}
    numeric_df = df.select_dtypes(include=["number"]).copy()
    st["non_numeric"] = [str(c) for c in df.columns if c not in numeric_df.columns]
    drop_cols = [c for c in numeric_df.columns if c.lower().startswith("unnamed") or c.lower() == "index"]
    st["index_like"] = [str(c) for c in drop_cols]
    if drop_cols:
        numeric_df = numeric_df.drop(columns=drop_cols)
    st["all_nan"] = [str(c) for c in numeric_df.columns if numeric_df[c].isna().all()]
    numeric_df = numeric_df.dropna(axis=1, how="all")
    if numeric_df.empty:
        return np.empty((0, 0), dtype=np.float32), st
    miss = numeric_df.isnull().mean()
    st["missing_ge_0.3"] = [str(c) for c in miss[miss >= max_missing_rate].index]
    numeric_df = numeric_df.drop(columns=miss[miss >= max_missing_rate].index)
    if numeric_df.empty:
        return np.empty((0, 0), dtype=np.float32), st
    na_before = numeric_df.isna()
    lg = ad._long_nan_mask(numeric_df, 32)   # KAMP code does NOT cut here; counted only
    st["long_gap_runs_ge32_interpolated"] = int(lg.to_numpy().sum()) if lg is not None else 0
    numeric_df = numeric_df.interpolate(method="linear", limit_direction="both")
    numeric_df = numeric_df.ffill().bfill()
    numeric_df = numeric_df.dropna(axis=1, how="any")
    if numeric_df.empty:
        return np.empty((0, 0), dtype=np.float32), st
    st["kept_cols"] = [str(c) for c in numeric_df.columns]
    st["fill"] = _fill_codes(na_before[numeric_df.columns].to_numpy(), np.zeros(numeric_df.shape, bool))
    return numeric_df.values.astype(np.float32), st


def run_kamp(out_dir):
    t0 = time.time()
    paths = kd.get_kamp_file_paths(data_dir=str(C.KAMP_DIR), min_rows=C.MIN_ROWS)
    all_files = sorted(str(p) for p in C.KAMP_DIR.rglob("*.parquet"))
    tr = CacheStream(None, "kamp_train")
    va = CacheStream(None, "kamp_val")
    tr_full, tr_pre, va_full, va_pre = [], [], [], []
    rows = []
    seq, stride, min_std = C.SEQ_LEN, C.STRIDE, 1e-6
    for pf in paths:
        rel = str(Path(pf).relative_to(C.KAMP_DIR))
        rec = dict(source="kamp", dataset=rel.split("/")[0], file=rel, size_bytes=Path(pf).stat().st_size)
        try:
            df = pd.read_parquet(pf)
            data, st = kamp_preprocess(df, C.MAX_MISSING)
            rec.update(raw_rows=len(df), raw_cols=df.shape[1])
            if data.ndim < 2 or data.shape[0] == 0:
                rec.update(status="no_usable_column", n_train=0, n_val=0)
                rows.append(rec)
                continue
            n_rows, n_features = data.shape
            rec.update(rows=n_rows, cols=n_features,
                       excl_non_numeric=len(st["non_numeric"]), excl_index_like=len(st["index_like"]),
                       excl_all_nan=len(st["all_nan"]), excl_missing=len(st["missing_ge_0.3"]),
                       kept_cols=";".join(st["kept_cols"])[:2000],
                       long_gap_positions_interpolated=st["long_gap_runs_ge32_interpolated"])
            if n_rows < C.MIN_ROWS or n_features < 3:
                rec.update(status="below_min_rows_or_cols", n_train=0, n_val=0)
                rows.append(rec)
                continue
            n_windows = max(1, (n_rows - seq) // stride + 1)
            ntr = nva = lowstd = interp_t = edge_t = interp_v = edge_v = 0
            cols_contrib = 0
            fill = st["fill"]
            for c in range(n_features):
                col = data[:, c]
                cw, starts = [], []
                for w in range(n_windows):
                    s = w * stride
                    e = s + seq
                    win = col[s:e].copy() if e <= n_rows else np.pad(col[s:], (0, seq - len(col[s:])), mode="edge")
                    win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
                    if win.std() < min_std:
                        lowstd += 1
                        continue
                    cw.append(win.astype(np.float32))
                    starts.append(s)
                n_w = len(cw)
                if n_w == 0:
                    continue
                cols_contrib += 1
                fc = fill[:, c]
                if C.VAL_SPLIT > 0 and n_w >= 2:
                    n_val = max(1, int(n_w * C.VAL_SPLIT))
                    n_tr = n_w - n_val
                    tr.extend(cw[:n_tr]); va.extend(cw[n_tr:])
                    ntr += n_tr; nva += n_val
                    for s in starts[:n_tr]:
                        interp_t += int((fc[s:s + seq] == 1).sum()); edge_t += int((fc[s:s + seq] == 2).sum())
                    for s in starts[n_tr:]:
                        interp_v += int((fc[s:s + seq] == 1).sum()); edge_v += int((fc[s:s + seq] == 2).sum())
                else:
                    tr.extend(cw); ntr += n_w
                    for s in starts:
                        interp_t += int((fc[s:s + seq] == 1).sum()); edge_t += int((fc[s:s + seq] == 2).sum())
            rec.update(status="windowed", n_train=ntr, n_val=nva, drop_lowstd=lowstd, cand_windows=n_windows * n_features,
                       cols_contributing=cols_contrib, remainder_rows=n_rows - n_windows * stride,
                       interp_train=interp_t, edge_train=edge_t, interp_val=interp_v, edge_val=edge_v)
        except Exception as e:  # same as run code: a failing file is skipped
            rec.update(status=f"read_or_process_error: {e}"[:200], n_train=0, n_val=0)
        rows.append(rec)
    for pf in all_files:
        if pf not in paths:
            rel = str(Path(pf).relative_to(C.KAMP_DIR))
            rows.append(dict(source="kamp", dataset=rel.split("/")[0], file=rel, size_bytes=Path(pf).stat().st_size,
                             status="not_selected (rows<512 or <3 numeric cols or unreadable)", n_train=0, n_val=0))
    pd.DataFrame(rows).to_csv(C.assert_outside_protected(out_dir / "kamp_files.csv"), index=False)
    return tr, va, paths, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-kamp", action="store_true")
    ap.add_argument("--skip-awesome", action="store_true")
    ap.add_argument("--v2", action="store_true",
                    help="corrected-loader corpus: KAMP read by the same loader, no cache to compare with")
    ap.add_argument("--only", nargs="*", help="smoke test on these Awesome domains (writes to outputs/rebuild_smoke)")
    args = ap.parse_args()
    AuditAwesome.ONLY = set(args.only) if args.only else None
    out = C.assert_outside_protected(C.OUT / ("rebuild_smoke" if args.only else "rebuild"))
    out.mkdir(parents=True, exist_ok=True)
    summary = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}

    if not args.skip_kamp:
        # KAMP windows: hash every window (no cache exists to compare against)
        orig_extend = CacheStream.extend

        def kextend(self, ws):
            if self.mm is not None:
                return orig_extend(self, ws)
            k = len(ws)
            if k == 0:
                return
            block = np.ascontiguousarray(np.stack(ws).astype(np.float32, copy=False)).view(np.uint32)
            f, p = win_hash(block)
            self.__dict__.setdefault("_f", []).append(f)
            self.__dict__.setdefault("_p", []).append(p)
            self.n += k
        CacheStream.extend = kextend
        tr, va, paths, dt = run_kamp(out)
        CacheStream.extend = orig_extend
        for s, name in ((tr, "kamp_train"), (va, "kamp_val")):
            f = np.concatenate(s.__dict__.get("_f", [np.zeros(0, np.uint64)]))
            p = np.concatenate(s.__dict__.get("_p", [np.zeros(0, np.uint64)]))
            np.save(out / f"{name}_hash.npy", f)
            np.save(out / f"{name}_prefix.npy", p)
        summary["kamp"] = {"files_selected": len(paths), "train": tr.n, "val": va.n, "seconds": round(dt)}
        print("KAMP", summary["kamp"], flush=True)

    if not args.skip_awesome:
        if args.v2:
            meta, train_mm, val_mm = {"n_train": None, "n_val": None, "config_hash": None}, None, None
        else:
            meta = json.loads((C.CACHE_DIR / "cache_config.json").read_text())
            train_mm = np.memmap(C.CACHE_DIR / "train_windows.bin", dtype="float32", mode="r",
                                 shape=(meta["n_train"], C.SEQ_LEN))
            val_mm = np.memmap(C.CACHE_DIR / "val_windows.bin", dtype="float32", mode="r",
                               shape=(meta["n_val"], C.SEQ_LEN))
        t0 = time.time()
        ds = AuditAwesome(out / "awesome_pieces.csv.gz", train_mm, val_mm,
                          awesome_data_dir=str(C.AWESOME_DIR), seq_len=C.SEQ_LEN, stride=C.STRIDE,
                          min_rows=C.AWESOME_MIN_ROWS, max_missing_rate=C.MAX_MISSING,
                          max_windows_per_domain=-1, val_split=C.VAL_SPLIT,
                          extra_data_dirs=[str(C.POST_DIR)] + ([str(C.KAMP_DIR)] if args.v2 else []))
        tr, va = ds.train_samples, ds.val_samples
        if args.v2:
            pad_ok = None
        else:
            pad_cache = json.loads((C.CACHE_DIR / "pad_lengths.json").read_text())
            pad_ok = ({int(k): v for k, v in pad_cache["train"].items()} == ds.train_pad
                      and pad_cache.get("val", {}) == {})
        summary["awesome"] = {
            "cache_dir": str(C.CACHE_DIR), "cache_n_train": meta["n_train"], "cache_n_val": meta["n_val"],
            "rebuilt_train": tr.n, "rebuilt_val": va.n,
            "train_mismatch_windows": tr.mismatch, "val_mismatch_windows": va.mismatch,
            "train_overflow": tr.overflow, "val_overflow": va.overflow,
            "first_train_mismatch": tr.first_mismatch, "first_val_mismatch": va.first_mismatch,
            "pad_lengths_identical": pad_ok, "n_padded_train": len(ds.train_pad),
            "gap_pieces": ds.gap_pieces, "gap_pieces_dropped": ds.gap_pieces_dropped,
            "nonfinite_dropped": ds.nonfinite_dropped, "nonfinite_by_domain": ds.nonfinite_by_domain,
            "config_hash_recomputed": ds._config_hash(), "cache_config_hash": meta["config_hash"],
            "code_dir": str(C.CODE_DIR), "mode": "v2 (no cache comparison)" if args.v2 else "audit vs run cache",
            "seconds": round(time.time() - t0),
        }
        for sp, st in (("train", tr), ("val", va)):
            f, pr = stream_hashes(st)
            np.save(out / f"awesome_{sp}_hash.npy", f); np.save(out / f"awesome_{sp}_prefix.npy", pr)
            if st.__dict__.get("_u"):
                np.save(out / f"awesome_{sp}_nunique.npy", np.concatenate(st._u))
        pd.DataFrame(ds.file_rows).to_csv(out / "awesome_files.csv", index=False)
        pd.DataFrame(ds.seg_rows).to_csv(out / "awesome_segments.csv.gz", index=False)
        (out / "excluded_columns.json").write_text(json.dumps(
            {d: {r: sorted(v) for r, v in rs.items()} for d, rs in COLDROP.items()}, indent=1, ensure_ascii=False))
        (out / "empty_segments.json").write_text(json.dumps(EMPTY, indent=1, ensure_ascii=False))
        print("AWESOME", json.dumps(summary["awesome"], indent=1), flush=True)

    summary["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    name = "rebuild_summary.json" if not (args.skip_kamp or args.skip_awesome) else \
        ("rebuild_summary_kamp.json" if args.skip_awesome else "rebuild_summary_awesome.json")
    (out / name).write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
