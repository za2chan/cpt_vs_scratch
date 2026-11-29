#!/usr/bin/env python
"""2026-11-17 forgetting check — masked-reconstruction val loss on the ORIGINAL pre-training distribution
(Time Series Pile, official MOMENT scope, 512/512 windows, tail 2% of each piece = cache/pile_official_seq512 built by
cpt_vs_scratch/pile/pile_windows.py) for public MOMENT-1-small and the R+M+B-study checkpoints.

Same batches / fixed masks (VAL_SEED) / per-window normalization / loss as scripts/04_eval_val.py and train.py `evaluate`.
Note: these windows come from MOMENT's own pre-training files, so for the public model this is a *retention* loss, not a
held-out loss; it is used only to compare checkpoints relative to N=0.
Per-source loss uses the contiguous source blocks of domain_counts.json (units are written in sorted order).

Usage: 07_eval_pile.py            -> results/lr_probe/pile_val_loss.csv (+ per-window npz cache per checkpoint; reruns skip)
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

CACHE = HERE/'cache'/'pile_official_seq512'
OUT = HERE/'results'/'lr_probe'
BUD = [1000, 2000, 4000, 8000, 16000]


def checkpoints():
    rows = [('ZERO_BASE', 'CPT', 1e-3, 0, HERE/'runs/main/R_CPT_s0_lr1e-3/models/model_N000000.pth', 'A1')]
    for c in ['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB']:
        for n in BUD:
            p = HERE/f'runs/main/{c}_CPT_s0_lr1e-3/models/model_N{n:06d}.pth'
            if c == 'RM' and n == 16000:
                p = HERE/'runs/recover/RM_CPT_s0_lr1e-3/models/model_N016000.pth'   # original file unreadable (NFS)
            rows.append((c, 'CPT', 1e-3, n, p, 'A1'))
    for n in BUD:
        rows.append(('RMB', 'SCR', 1e-3, n, HERE/f'runs/main/RMB_SCR_s0_lr1e-3/models/model_N{n:06d}.pth', 'A2'))
    for init, arm in [('CPT', 'A1'), ('SCR', 'A2')]:
        for n in [1000, 2000, 4000]:
            rows.append(('RMB', init, 3e-4, n, HERE/f'runs/pilot4k/{init}_s0_lr3e-4/models/model_N{n:06d}.pth', arm))
    for n in [1000, 2000, 4000]:
        rows.append(('RMB', 'CPT', 1e-4, n, HERE/f'runs/lr_probe/CPT_s0_lr1e-4/models/model_N{n:06d}.pth', 'A1'))
    return pd.DataFrame(rows, columns=['corpus', 'init', 'peak_lr', 'N', 'path', 'arm'])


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


def source_labels(n_val):
    dc = json.loads((CACHE/'domain_counts.json').read_text())
    lab = np.concatenate([np.full(v['val_windows'], k.split('/')[0], dtype=object) for k, v in dc.items()])
    assert len(lab) == n_val, (len(lab), n_val)
    return lab


def main():
    device = torch.device('cuda')
    cache = WindowCache(CACHE)
    src = source_labels(cache.n_val)
    (OUT/'pile_per_window').mkdir(parents=True, exist_ok=True)
    ck = checkpoints()
    res = []
    for r in ck.itertuples():
        tag = f'{r.corpus}_{r.init}_lr{r.peak_lr:g}_N{r.N:06d}'
        f = OUT/'pile_per_window'/f'{tag}.npz'
        if not Path(r.path).exists():
            print('missing', r.path, flush=True); continue
        if not f.exists():
            model = T.build_model(r.arm, 0).to(device)
            sd = torch.load(r.path, map_location='cpu', weights_only=False)['model_state_dict']
            model.load_state_dict(sd); model.eval()
            se, cnt = np.zeros(cache.n_val), np.zeros(cache.n_val)
            vs = ValStream(cache, 2048)
            for b, batch in enumerate(DataLoader(vs, batch_size=None, num_workers=0, generator=T.loader_generator())):
                rows = vs.rows[b*2048:(b+1)*2048]
                se[rows], cnt[rows] = per_window(model, batch, device)
            np.savez(f, se=se, cnt=cnt, path=str(r.path))
            del model; torch.cuda.empty_cache()
        z = np.load(f)
        se, cnt = z['se'], z['cnt']
        row = dict(corpus=r.corpus, init=r.init, peak_lr=r.peak_lr, N=r.N, pile_loss=se.sum() / cnt.sum())
        for s in sorted(set(src)):
            m = src == s
            row[f'pile_{s}'] = se[m].sum() / cnt[m].sum()
        res.append(row); print(tag, round(row['pile_loss'], 5), flush=True)
    df = pd.DataFrame(res)
    df.to_csv(OUT/'pile_val_loss.csv', index=False)
    print(df.round(4).to_string())


if __name__ == '__main__':
    main()
