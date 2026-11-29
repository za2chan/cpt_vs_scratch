#!/usr/bin/env python
"""Stage 1 — per-window provenance index for the R/M/B pretraining datasets.

Runs the *unchanged* v3 loader (final_retrain_v3/mfm/data/awesome_dataset.py) on one
dataset folder with the v3 run settings (seq_len=stride=512, min_rows=512,
max_missing_rate=0.3, min_series_std=1e-6) and val_split=0, so every valid window is
collected. Three loader functions are re-compiled from their own source with logging
lines added (no logic change) to record, for every window:
    file (relative path), segment index in the file, group key of the segment
    (for `segment: group` rules), column name, NaN-free piece start row, window index
    inside the piece (-> row offset), 64-bit content hash and 16-value prefix key
    (same hash as corpus_audit_final_post/scripts/audit_rebuild.py).
Read-only: no cache dir, no writes outside OUT.

Usage: nomax_env/bin/python -B 01_index_windows.py <dataset_key>
"""
import inspect
import os
import sys
import textwrap
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

CODE_DIR = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3")
DATA = Path("/mnt/data/MFM_data")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "index"
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, "/mnt/workspace/jaechan_lee/project/corpus_audit_final_post/scripts")

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import mfm.data.awesome_dataset as M   # noqa: E402

RNG_R = (np.random.default_rng(20261028).integers(1, 2**63, size=512, dtype=np.uint64) | np.uint64(1))
PREFIX = 16

DATASETS = {
    # key: (field, root, folder name)
    "IMS":      ("R", DATA / "awesome_industrial_dataset", "NASA_4_Bearings"),
    "XJTU":     ("R", DATA / "awesome_industrial_dataset", "XJTU-SY Bearing Datasets"),
    "PHM09":    ("R", DATA / "awesome_industrial_dataset", "Gearbox Fault Detection"),
    "BOSCH":    ("M", DATA / "post_awesome_dataset", "Bosch CNC Machining"),
    "NASAMILL": ("M", DATA / "awesome_industrial_dataset", "NASA_3_Milling"),
    "CNCMILL":  ("M", DATA / "awesome_industrial_dataset", "CNC Mill Tool Wear"),
    "HIRF":     ("B", DATA / "awesome_industrial_dataset", "NASA_15_High-Intensity Radiated Field (HIRF) Battery"),
    "PAN18650": ("B", DATA / "awesome_industrial_dataset", "Panasonic 18650PF Li-ion Battery Data"),
    "NASABATT": ("B", DATA / "awesome_industrial_dataset", "NASA_5_Batteries"),
    "KAMP9":    ("B", DATA / "kamp_dataset", "9_전자부품(배터리팩) 품질보증 AI 데이터셋"),
    "KAMP11":   ("B", DATA / "kamp_dataset", "11_전자부품(배터리팩) 예지보전 AI 데이터셋"),
}

PROV = {"segs": {}, "cur_file": None, "rows": []}


def _recompile(fn, edits, owner=None):
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new, count in edits:
        assert src.count(old) == count, (fn.__name__, old, src.count(old))
        src = src.replace(old, new)
    ns = {}
    exec(compile(src, f"<patched {fn.__name__}>", "exec"), M.__dict__, ns)
    new_fn = ns[fn.__name__]
    if owner is None:
        setattr(M, fn.__name__, new_fn)
    else:
        setattr(owner, fn.__name__, new_fn)


# 1) remember the column names of every non-empty cleaned array (keyed by id(arr))
_recompile(M._df_to_numeric_array, [(
    "        arr[long_gap[num_df.columns].to_numpy()] = np.nan\n    return arr\n",
    "        arr[long_gap[num_df.columns].to_numpy()] = np.nan\n"
    "    _PROVX['segs'][id(arr)] = {'cols': [str(c) for c in num_df.columns], 'key': None}\n    return arr\n", 1)])
# 2) remember the group key of every segment produced by _split_by_group
_recompile(M._split_by_group, [(
    "        if arr.size > 0:\n            segments.append(arr)\n",
    "        if arr.size > 0:\n            segments.append(arr)\n"
    "            _PROVX['segs'][id(arr)]['key'] = key\n", 1)])
# 3) per column piece: which windows were kept (piece start row, window index)
_recompile(M.AwesomePretrain_Dataset._add_segment_windows, [
    ("        col_windows: List[np.ndarray] = []\n",
     "        col_windows: List[np.ndarray] = []\n        _kept = []\n", 1),
    ("            col_windows.append(win.astype(np.float32))\n",
     "            col_windows.append(win.astype(np.float32))\n            _kept.append(w_idx)\n", 1),
    ("        n_w = len(col_windows)\n        if n_w == 0:\n            continue\n",
     "        n_w = len(col_windows)\n        if n_w == 0:\n            continue\n"
     "        _PROVX['pieces'].append((id(arr), col_idx, int(a), list(_kept)))\n", 1),
], owner=M.AwesomePretrain_Dataset)
M._PROVX = {"segs": {}, "pieces": []}

_orig_add_padded = M.AwesomePretrain_Dataset._add_padded_windows


def _no_pad(self, arr, max_windows):
    raise RuntimeError("pad_short path reached — not expected for R/M/B datasets")


M.AwesomePretrain_Dataset._add_padded_windows = _no_pad


def win_hash(block_u32):
    x = block_u32.astype(np.uint64)
    with np.errstate(over="ignore"):
        pre = (x[:, :PREFIX] * RNG_R[:PREFIX]).sum(axis=1, dtype=np.uint64)
        full = pre + (x[:, PREFIX:] * RNG_R[PREFIX:]).sum(axis=1, dtype=np.uint64)
    return full, pre


def main(key):
    field, root, folder = DATASETS[key]
    OUT.mkdir(parents=True, exist_ok=True)
    empty = OUT / "_empty_root"
    empty.mkdir(exist_ok=True)
    ds = M.AwesomePretrain_Dataset(
        awesome_data_dir=str(empty), seq_len=512, stride=512, min_rows=512, min_cols=1,
        max_missing_rate=0.3, min_series_std=1e-6, max_windows_per_domain=-1,
        val_split=0.0, verbose=False, cache_dir=None, extra_data_dirs=[])
    assert len(ds.train_samples) == 0
    domain_dir = root / folder
    recs = {k: [] for k in ("file", "seg_idx", "seg_key", "col", "piece_start", "w_idx", "row_start")}
    hashes, prefixes, nuniq = [], [], []

    orig_pf = M.AwesomePretrain_Dataset._process_file

    def logged_process_file(self, fp, domain, cfg, max_windows, use_transpose=False):
        M._PROVX["segs"].clear(); M._PROVX["pieces"].clear()
        n0 = len(self.train_samples)
        out = orig_pf(self, fp, domain, cfg, max_windows, use_transpose)
        new = self.train_samples[n0:]
        rel = str(fp.relative_to(domain_dir))
        seg_order = {}
        k = 0
        for sid, ci, a, kept in M._PROVX["pieces"]:
            seg = M._PROVX["segs"][sid]
            si = seg_order.setdefault(sid, len(seg_order))
            skey = seg["key"]
            skey = "|".join(map(str, skey)) if isinstance(skey, tuple) else ("" if skey is None else str(skey))
            for w in kept:
                recs["file"].append(rel); recs["seg_idx"].append(si); recs["seg_key"].append(skey)
                recs["col"].append(seg["cols"][ci]); recs["piece_start"].append(a)
                recs["w_idx"].append(w); recs["row_start"].append(a + w * 512)
                k += 1
        assert k == len(new), (rel, k, len(new))
        if new:
            blk = np.stack(new).astype(np.float32)
            u = blk.view(np.uint32)
            f, p = win_hash(u)
            hashes.append(f); prefixes.append(p)
            srt = np.sort(u, axis=1)
            nuniq.append(np.minimum(1 + (np.diff(srt, axis=1) != 0).sum(axis=1), 64).astype(np.uint8))
        del self.train_samples[n0:]
        return out

    M.AwesomePretrain_Dataset._process_file = logged_process_file
    t0 = time.time()
    ds._process_domain_dir(folder, domain_dir)
    df = pd.DataFrame(recs)
    df.insert(0, "dataset", key)
    df.insert(0, "field", field)
    df["hash"] = np.concatenate(hashes) if hashes else np.zeros(0, np.uint64)
    df["prefix"] = np.concatenate(prefixes) if prefixes else np.zeros(0, np.uint64)
    df["nunique_cap64"] = np.concatenate(nuniq) if nuniq else np.zeros(0, np.uint8)
    df.to_parquet(OUT / f"{key}.parquet", index=False)
    print(f"{key}: {len(df):,} windows, {df.file.nunique():,} files, "
          f"nonfinite_dropped={ds.nonfinite_dropped}, gap_pieces={ds.gap_pieces}, "
          f"gap_pieces_dropped={ds.gap_pieces_dropped}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
