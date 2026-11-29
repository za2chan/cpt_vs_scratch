#!/usr/bin/env python
"""Stage 2 — assemble the R+M+B v2 window cache in the format cpt_vs_scratch/train/data.py reads.

train_windows.bin = R_train, M_train, B_train rows in manifest order (3,000,000 x 512 float32)
val_windows.bin   = R_val, M_val, B_val rows in manifest order (25,800 + 19,966 + 20,885)
{train,val}_meta.parquet = row -> field, dataset, group_id, window_uid, hash (+ val_kind)
cache_config.json / pad_lengths.json as in the v3 cache (no padded windows: all 512 observed).
Every row is re-hashed after writing and compared with the manifest hash.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SPLIT = Path('/mnt/workspace/jaechan_lee/project/pretrain_domain_split')
MAN = SPLIT/'outputs'/'manifest'
PARTS = HERE/'cache'/'parts'
CACHE = HERE/'cache'/'rmb_v2_seq512'
FIELDS = ('R', 'M', 'B')

spec = importlib.util.spec_from_file_location('index_windows', SPLIT/'scripts'/'01_index_windows.py')
IW = importlib.util.module_from_spec(spec); spec.loader.exec_module(IW)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    man = {s: pd.concat([pd.read_parquet(MAN/f'{f}_{s}.parquet') for f in FIELDS], ignore_index=True)
           for s in ('train', 'val')}
    parts = {}
    for ds in sorted(set(man['train'].dataset) | set(man['val'].dataset)):
        z = np.load(PARTS/f'{ds}.npz')
        parts[ds] = {u: i for i, u in enumerate(z['uid'])}, z['windows']
    info = {}
    for s, m in man.items():
        out = np.memmap(CACHE/f'{s}_windows.bin', dtype='float32', mode='w+', shape=(len(m), 512))
        for ds, g in m.groupby('dataset', sort=False):
            pos, win = parts[ds]
            src = np.array([pos[u] for u in g.window_uid])
            out[g.index.to_numpy()] = win[src]
        out.flush(); del out
        chk = np.memmap(CACHE/f'{s}_windows.bin', dtype='float32', mode='r', shape=(len(m), 512))
        h = np.concatenate([IW.win_hash(np.asarray(chk[i:i + 200_000]).view(np.uint32))[0]
                            for i in range(0, len(m), 200_000)])
        assert (h == m.hash.to_numpy(np.uint64)).all(), f'{s}: hash mismatch'
        assert np.isfinite(chk).all(), f'{s}: non-finite'
        cols = ['field', 'dataset', 'group_id', 'window_uid', 'hash'] + (['val_kind'] if s == 'val' else [])
        m[cols].to_parquet(CACHE/f'{s}_meta.parquet', index=True)
        info[s] = {'n': len(m), 'by_field': m.field.value_counts().reindex(list(FIELDS)).astype(int).to_dict(),
                   'by_dataset': m.dataset.value_counts().sort_index().astype(int).to_dict(),
                   'bin_sha256': sha(CACHE/f'{s}_windows.bin')}
    manifest_sha = {f'{f}_{s}': sha(MAN/f'{f}_{s}.parquet') for f in FIELDS for s in ('train', 'val')}
    cfg_hash = hashlib.sha256(json.dumps([manifest_sha, info['train']['bin_sha256'], info['val']['bin_sha256']]).encode()).hexdigest()[:12]
    (CACHE/'cache_config.json').write_text(json.dumps({
        'config_hash': f'rmb_v2_{cfg_hash}', 'seq_len': 512, 'n_train': info['train']['n'], 'n_val': info['val']['n'],
        'manifest_dir': str(MAN), 'manifest_sha256': manifest_sha, 'order': 'R, M, B rows in manifest order',
        'loader': 'final_retrain_v3 AwesomePretrain_Dataset, seq_len=stride=512, val_split=0 (no per-channel 2% split)',
        'splits': info}, indent=1))
    (CACHE/'pad_lengths.json').write_text(json.dumps({'train': {}, 'val': {}}))
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
