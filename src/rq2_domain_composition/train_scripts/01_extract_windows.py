#!/usr/bin/env python
"""Stage 1 — extract the v2-manifest windows of one dataset with the unchanged v3 loader.

Reuses pretrain_domain_split/scripts/01_index_windows.py (imported, not copied): it runs the
v3 loader (final_retrain_v3/mfm/data/awesome_dataset.py) with the v3 run settings
(seq_len=stride=512, min_rows=512, max_missing_rate=0.3, min_series_std=1e-6) and
val_split=0, and records provenance for every window. Here the windows themselves are kept,
their window_uid is rebuilt exactly as in 04_build_split.py, and only the windows listed in
the v2 manifest ({R,M,B}_{train,val}.parquet) are written, each checked against the manifest
content hash. The v3 per-channel last-2% split is NOT applied (val_split=0).

Output: cache/parts/<DS>.npz with uid[], split[], windows[n,512] float32.
Usage: nomax_env/bin/python -B 01_extract_windows.py <dataset_key>
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SPLIT = Path('/mnt/workspace/jaechan_lee/project/pretrain_domain_split')
MAN = SPLIT/'outputs'/'manifest'                     # v2 (current); v1 is outputs/manifest_v1_20261111
OUT = HERE/'cache'/'parts'

spec = importlib.util.spec_from_file_location('index_windows', SPLIT/'scripts'/'01_index_windows.py')
IW = importlib.util.module_from_spec(spec); spec.loader.exec_module(IW)
M = IW.M


def manifest_rows(key):
    field = IW.DATASETS[key][0]
    parts = []
    for split in ('train', 'val'):
        d = pd.read_parquet(MAN/f'{field}_{split}.parquet', columns=['dataset', 'window_uid', 'hash'])
        parts.append(d[d.dataset == key].assign(split=split))
    return pd.concat(parts, ignore_index=True)


def main(key):
    field, root, folder = IW.DATASETS[key]
    want = manifest_rows(key)
    want_idx = dict(zip(want.window_uid, range(len(want))))
    OUT.mkdir(parents=True, exist_ok=True)
    empty = OUT/'_empty_root'; empty.mkdir(exist_ok=True)
    ds = M.AwesomePretrain_Dataset(
        awesome_data_dir=str(empty), seq_len=512, stride=512, min_rows=512, min_cols=1,
        max_missing_rate=0.3, min_series_std=1e-6, max_windows_per_domain=-1,
        val_split=0.0, verbose=False, cache_dir=None, extra_data_dirs=[])
    assert len(ds.train_samples) == 0
    domain_dir = root/folder
    out = np.full((len(want), 512), np.nan, dtype=np.float32)
    found = np.zeros(len(want), dtype=bool)
    n_seen = [0]
    orig_pf = M.AwesomePretrain_Dataset._process_file

    def keep_process_file(self, fp, domain, cfg, max_windows, use_transpose=False):
        M._PROVX['segs'].clear(); M._PROVX['pieces'].clear()
        n0 = len(self.train_samples)
        res = orig_pf(self, fp, domain, cfg, max_windows, use_transpose)
        new = self.train_samples[n0:]
        rel = str(fp.relative_to(domain_dir))
        k = 0
        for sid, ci, a, kept in M._PROVX['pieces']:
            seg = M._PROVX['segs'][sid]
            skey = seg['key']
            skey = '|'.join(map(str, skey)) if isinstance(skey, tuple) else ('' if skey is None else str(skey))
            for w in kept:
                uid = f"{key}|{rel}|{skey}|{seg['cols'][ci]}|{int(a)}|{int(w)}"
                j = want_idx.get(uid)
                if j is not None:
                    assert not found[j], uid
                    out[j] = np.asarray(new[k], dtype=np.float32)
                    found[j] = True
                k += 1
        assert k == len(new), (rel, k, len(new))
        n_seen[0] += k
        del self.train_samples[n0:]
        return res

    M.AwesomePretrain_Dataset._process_file = keep_process_file
    t0 = time.time()
    ds._process_domain_dir(folder, domain_dir)
    missing = int((~found).sum())
    if missing:
        raise SystemExit(f'{key}: {missing} manifest windows not produced by the loader')
    full, _ = IW.win_hash(out.view(np.uint32))
    bad = int((full != want.hash.to_numpy(np.uint64)).sum())
    if bad:
        raise SystemExit(f'{key}: {bad} windows differ from the manifest hash')
    np.savez(OUT/f'{key}.npz', uid=want.window_uid.to_numpy(str), split=want.split.to_numpy(str), windows=out)
    print(f'{key}: loader windows {n_seen[0]:,}; kept train {int((want.split == "train").sum()):,} '
          f'val {int((want.split == "val").sum()):,}; all manifest hashes match; {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
