#!/usr/bin/env python
"""Stage 6 — per-corpus caches for the 7 corpus combinations (R, M, B, RM, RB, MB; RMB = rmb_v2_seq512).

Each train_windows.bin holds the chosen fields' rows of cache/rmb_v2_seq512 in R, M, B order
(1,000,000 per field, the same v2 manifest windows). val_windows.bin / val_meta.parquet are byte
copies of the R+M+B val (66,651 windows), so every model is scored on the same val windows and masks.
Rows are re-hashed and checked against the manifest hash; val bytes are checked by sha256.
Writes cache/<C>_v2_seq512/ and results/combo_caches.json.
"""
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SRC = HERE/'cache'/'rmb_v2_seq512'
SPLIT = Path('/mnt/workspace/jaechan_lee/project/pretrain_domain_split')
COMBOS = ['R', 'M', 'B', 'RM', 'RB', 'MB']
spec = importlib.util.spec_from_file_location('index_windows', SPLIT/'scripts'/'01_index_windows.py')
IW = importlib.util.module_from_spec(spec); spec.loader.exec_module(IW)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    src_cfg = json.loads((SRC/'cache_config.json').read_text())
    tm = pd.read_parquet(SRC/'train_meta.parquet')
    src = np.memmap(SRC/'train_windows.bin', dtype='float32', mode='r', shape=(len(tm), 512))
    val_sha = src_cfg['splits']['val']['bin_sha256']
    report = {'RMB': {'cache': str(SRC), 'n_train': len(tm), 'by_field': tm.field.value_counts().reindex(list('RMB')).astype(int).to_dict()}}
    for c in COMBOS:
        out = HERE/'cache'/f'{c}_v2_seq512'; out.mkdir(parents=True, exist_ok=True)
        rows = np.concatenate([np.flatnonzero(tm.field.to_numpy() == f) for f in c])
        meta = tm.iloc[rows].reset_index(drop=True)
        mm = np.memmap(out/'train_windows.bin', dtype='float32', mode='w+', shape=(len(rows), 512))
        for i in range(0, len(rows), 250_000):
            mm[i:i + 250_000] = src[rows[i:i + 250_000]]
        mm.flush(); del mm
        chk = np.memmap(out/'train_windows.bin', dtype='float32', mode='r', shape=(len(rows), 512))
        h = np.concatenate([IW.win_hash(np.asarray(chk[i:i + 250_000]).view(np.uint32))[0] for i in range(0, len(rows), 250_000)])
        assert (h == meta.hash.to_numpy(np.uint64)).all(), f'{c}: hash mismatch'
        meta.to_parquet(out/'train_meta.parquet', index=True)
        for f in ('val_windows.bin', 'val_meta.parquet', 'pad_lengths.json'):
            shutil.copyfile(SRC/f, out/f)
        assert sha(out/'val_windows.bin') == val_sha, f'{c}: val bytes differ'
        tsha = sha(out/'train_windows.bin')
        by_field = meta.field.value_counts().reindex(list(c)).astype(int).to_dict()
        assert all(v == 1_000_000 for v in by_field.values()), (c, by_field)
        cfg = {'config_hash': f'{c.lower()}_v2_' + hashlib.sha256((tsha + val_sha).encode()).hexdigest()[:12],
               'seq_len': 512, 'n_train': len(rows), 'n_val': src_cfg['n_val'], 'fields': list(c),
               'source_cache': str(SRC), 'source_config_hash': src_cfg['config_hash'],
               'manifest_dir': src_cfg['manifest_dir'], 'manifest_sha256': src_cfg['manifest_sha256'],
               'order': f'{", ".join(c)} rows of the source train cache in source order; val = byte copy of source val',
               'splits': {'train': {'n': len(rows), 'by_field': by_field, 'bin_sha256': tsha},
                          'val': src_cfg['splits']['val']}}
        (out/'cache_config.json').write_text(json.dumps(cfg, indent=1))
        report[c] = {'cache': str(out), 'n_train': len(rows), 'by_field': by_field, 'steps_per_epoch': len(rows) // 2048,
                     'val_sha_equal_rmb': True, 'train_hashes_match_manifest': True}
        print(c, report[c], flush=True)
    (HERE/'results'/'combo_caches.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
