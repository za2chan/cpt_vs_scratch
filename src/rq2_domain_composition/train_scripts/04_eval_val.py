#!/usr/bin/env python
"""Stage 4 — per-field and per-dataset val reconstruction loss of a run's 4k model.

Same batches, masks and loss as cpt_vs_scratch train.py `evaluate` (ValStream over all val windows in
cache order, masks from the fixed VAL_SEED, batch 2,048; per-window normalization, MSE on masked
observed points, bf16 autocast). Squared error and point counts are kept per window, then pooled:
  loss_F = sum SE over field F / sum points over F   (= train.py's global definition restricted to F)
  primary = (loss_R + loss_M + loss_B) / 3
The pooled total over all val windows is checked against train.py's own masked_loss on each batch.
Usage: 04_eval_val.py <run_dir> [model file name, default model_N004000.pth]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train')
from data import PATCH_LEN, ValStream, WindowCache   # noqa: E402
import train as T   # noqa: E402

CACHE = HERE/'cache'/'rmb_v2_seq512'


@torch.no_grad()
def per_window(model, batch, device):
    x = batch['x'].to(device).unsqueeze(1)
    im = batch['input_mask'].to(device).long()
    pm = batch['patch_mask'].to(device).float()
    w = im.unsqueeze(1).float()
    n = w.sum(-1, keepdim=True).clamp(min=1.0)
    mean = (x * w).sum(-1, keepdim=True) / n
    std = (((x - mean) ** 2 * w).sum(-1, keepdim=True) / n).sqrt().clamp(min=1e-8)
    xn = (x - mean) / std * w
    seq_mask = pm.repeat_interleave(PATCH_LEN, dim=1)
    target = (1 - seq_mask) * im
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        out = model(x_enc=xn, input_mask=im, mask=seq_mask)
    sq = (out.reconstruction.float() - xn) ** 2 * target.unsqueeze(1)
    return sq.sum(dim=(1, 2)).double().cpu().numpy(), target.sum(-1).double().cpu().numpy()


def main(run_dir, model_name='model_N004000.pth'):
    run_dir = Path(run_dir)
    ident = json.loads((run_dir/'run.json').read_text())['identity']
    device = torch.device('cuda')
    cache = WindowCache(CACHE)
    model = T.build_model(ident['arm'], ident['seed']).to(device)
    ck = torch.load(run_dir/'models'/model_name, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state_dict']); model.eval()
    se, cnt = np.zeros(cache.n_val), np.zeros(cache.n_val)
    check_tot = check_cnt = 0.0
    vs = ValStream(cache, 2048)
    for b, batch in enumerate(DataLoader(vs, batch_size=None, num_workers=0, generator=T.loader_generator())):
        rows = vs.rows[b*2048:(b+1)*2048]
        s, c = per_window(model, batch, device)
        se[rows], cnt[rows] = s, c
        _, s2, c2 = T.masked_loss(model, batch, device)
        check_tot += float(s2); check_cnt += float(c2)
    meta = pd.read_parquet(CACHE/'val_meta.parquet')
    meta['se'], meta['cnt'] = se, cnt
    pooled = lambda g: float(g.se.sum() / g.cnt.sum())
    by_field = {f: pooled(meta[meta.field == f]) for f in 'RMB'}
    by_dataset = {f'{f}:{d}': pooled(g) for (f, d), g in meta.groupby(['field', 'dataset'])}
    by_kind = {f'{f}:{k}': pooled(g) for (f, k), g in meta.groupby(['field', 'val_kind'])}
    all_pooled = pooled(meta)
    res = {'run': run_dir.name, 'model': model_name, 'arm': ident['arm'], 'peak_lr': ident['peak_lr'],
           'loss_R': by_field['R'], 'loss_M': by_field['M'], 'loss_B': by_field['B'],
           'primary_mean3': float(np.mean(list(by_field.values()))), 'pooled_all_val': all_pooled,
           'train_py_masked_loss_pooled': check_tot / check_cnt,
           'n_val_by_field': meta.field.value_counts().reindex(list('RMB')).astype(int).to_dict(),
           'by_dataset': by_dataset, 'by_val_kind': by_kind,
           'saved_val_loss_in_ckpt': ck['meta'].get('val_loss')}
    assert abs(res['pooled_all_val'] - res['train_py_masked_loss_pooled']) < 1e-5 * max(1.0, all_pooled), res
    (run_dir/'logs'/f'val_rmb_{Path(model_name).stem}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('run', 'loss_R', 'loss_M', 'loss_B', 'primary_mean3', 'pooled_all_val',
                                            'train_py_masked_loss_pooled', 'saved_val_loss_in_ckpt')}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
