#!/usr/bin/env python
"""Stage 3 — check the R+M+B cache through the actual training loader (cpt_vs_scratch/train/data.py).

* WindowCache sizes and per-field / per-dataset composition of train and val
* train/val disjointness (window_uid and content hash) and agreement with the v2 manifest files
* every optimizer step 0..3999 gets exactly 2,048 windows (one process, no gradient accumulation)
* window IDs of the first batches and cumulative per-field sample counts at checkpoints
* ValStream covers every val window exactly once, in cache order
Writes results/loader_check.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train')
from data import TrainStream, ValStream, WindowCache   # noqa: E402

CACHE = HERE/'cache'/'rmb_v2_seq512'
MAN = Path('/mnt/workspace/jaechan_lee/project/pretrain_domain_split/outputs/manifest')
SEED, BATCH, STOP = 0, 2048, 4000
MARKS = (1, 500, 900, 1464, 1800, 3600, 4000)


def main():
    cache = WindowCache(CACHE)
    tm = pd.read_parquet(CACHE/'train_meta.parquet'); vm = pd.read_parquet(CACHE/'val_meta.parquet')
    out = {'cache': cache.identity(), 'manifest_dir': str(MAN)}
    assert cache.n_train == len(tm) and cache.n_val == len(vm)
    out['train_by_field'] = tm.field.value_counts().reindex(list('RMB')).astype(int).to_dict()
    out['val_by_field'] = vm.field.value_counts().reindex(list('RMB')).astype(int).to_dict()
    out['train_by_dataset'] = tm.groupby(['field', 'dataset']).size().pipe(lambda s: {f'{a}:{b}': int(v) for (a, b), v in s.items()})
    out['val_by_dataset'] = vm.groupby(['field', 'dataset']).size().pipe(lambda s: {f'{a}:{b}': int(v) for (a, b), v in s.items()})
    exp_train, exp_val = {'R': 1_000_000, 'M': 1_000_000, 'B': 1_000_000}, {'R': 25_800, 'M': 19_966, 'B': 20_885}
    out['counts_ok'] = out['train_by_field'] == exp_train and out['val_by_field'] == exp_val
    for s, m in (('train', tm), ('val', vm)):
        ref = pd.concat([pd.read_parquet(MAN/f'{f}_{s}.parquet', columns=['window_uid']) for f in 'RMB'], ignore_index=True)
        assert (ref.window_uid.to_numpy() == m.window_uid.to_numpy()).all(), f'{s} rows differ from manifest'
    out['rows_equal_manifest_order'] = True
    out['train_val_uid_overlap'] = int(len(set(tm.window_uid) & set(vm.window_uid)))
    out['train_val_hash_overlap'] = int(len(set(tm.hash.tolist()) & set(vm.hash.tolist())))
    out['observed_all_512'] = bool((cache.observed['train'] == 512).all() and (cache.observed['val'] == 512).all())

    stream = TrainStream(cache, SEED, BATCH, 0, STOP)
    out['steps_per_epoch'] = stream.steps_per_epoch
    out['dropped_per_epoch'] = cache.n_train - stream.steps_per_epoch * BATCH
    field = tm.field.map({'R': 0, 'M': 1, 'B': 2}).to_numpy(np.int8)
    cum = np.zeros(3, dtype=np.int64); marks = {}; sizes = set(); first = {}
    for k in range(STOP):
        idx = stream.indices(k)
        sizes.add(len(idx))
        cum += np.bincount(field[idx], minlength=3)
        if k < 3:
            first[k] = {'n': len(idx), 'first5_rows': idx[:5].tolist(),
                        'first5_uid': tm.window_uid.iloc[idx[:5]].tolist(),
                        'by_field': dict(zip('RMB', np.bincount(field[idx], minlength=3).tolist()))}
        if k + 1 in MARKS:
            marks[k + 1] = {**dict(zip('RMB', cum.tolist())), 'share_R/M/B': (cum / cum.sum()).round(4).tolist()}
    e0 = np.concatenate([stream.indices(k) for k in range(stream.steps_per_epoch)])
    out['epoch0_unique'] = int(len(np.unique(e0))) == len(e0)
    out['batch_sizes_seen'] = sorted(sizes)
    out['first_batches'] = first
    out['cumulative_samples_by_field'] = marks
    out['effective_batch'] = {'per_step_windows': BATCH, 'processes': 1, 'grad_accumulation': 1,
                              'note': 'train.py does one forward/backward of the whole 2,048-window batch per optimizer step on one GPU'}
    rows = np.concatenate([ValStream(cache, BATCH).rows[b*BATCH:(b+1)*BATCH] for b in range(len(ValStream(cache, BATCH)))])
    out['val_stream_covers_all_in_order'] = bool((rows == np.arange(cache.n_val)).all())
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results'/'loader_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ('first_batches',)}, indent=1))
    assert out['counts_ok'] and out['train_val_uid_overlap'] == 0 and out['train_val_hash_overlap'] == 0
    assert out['batch_sizes_seen'] == [BATCH] and out['val_stream_covers_all_in_order'] and out['epoch0_unique']


if __name__ == '__main__':
    main()
