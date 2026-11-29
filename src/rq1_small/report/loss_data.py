#!/usr/bin/env python3
"""Training and validation reconstruction loss for the report (§2). Writes loss_summary.json.

train curve : stable-phase (warmup + constant peak LR) per-step train loss (masked MSE, dropout on), averaged in
              log-spaced step bins; 3 training seeds up to 57.6k, seed 0 alone from 57.6k to 115.2k.
              A2 − A1 per bin is paired within a seed (same seed = identical windows and masks per step).
train end   : mean train loss over the last 200 decay steps of every budget-N model (all budgets end at 0.1 x peak LR).
val         : full validation reconstruction loss (750,923 windows, fixed masks, eval mode) of each budget-N model
              and of the saved stable states; step 0 of A0 (public weights) and R (random init) from val_step0.json.
"""
import json
from pathlib import Path

import numpy as np

RUNS = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/runs/main')
HERE = Path(__file__).resolve().parent
CONDS = {'A1 1e-3': ('A1', '1e-3'), 'A2 1e-3': ('A2', '1e-3'), 'A1 1e-4': ('A1', '1e-4')}
B = [2000, 4000, 8000, 16000, 32000, 64000]
BX = [76700, 96000, 128000]                                   # seed 0 only
SPLIT, END = 57600, 115200
TAIL = 200


def steps(run, phase):
    return np.array([json.loads(l)['loss'] for l in open(run/'logs'/f'steps_{phase}.jsonl')])


def val(run):
    return {(r['phase'], r['step']): r['val_loss'] for r in map(json.loads, open(run/'logs/val_full.jsonl'))}


edges = np.unique(np.round(np.geomspace(1, END + 1, 71)).astype(int))   # step k is the (k+1)-th update
centers = np.sqrt(edges[:-1] * edges[1:])


def binned(L, lo, hi):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        a2, b2 = max(a, lo), min(b, hi)
        out.append(float(L[a2 - 1:b2 - 1].mean()) if b2 > a2 and len(L) >= b2 - 1 else None)
    return out


out = {'bins': {'lo': edges[:-1].tolist(), 'hi': edges[1:].tolist(), 'center': centers.tolist()}, 'split': SPLIT, 'end': END,
       'budgets': B, 'ext_budgets': BX, 'tail': TAIL, 'curve': {}, 'curve_s0': {}, 'gap': {}, 'gap_s0': {},
       'train_end': {}, 'val': {}, 'val_stable': {}, 'step1': {}}
raw = {}
for c, (arm, lr) in CONDS.items():
    runs = [RUNS/f'{arm}_s{s}_lr{lr}' for s in range(3)]
    Ls = [steps(r, 'stable') for r in runs]
    assert all(len(L) >= SPLIT for L in Ls) and len(Ls[0]) == END, (c, [len(L) for L in Ls])
    raw[c] = Ls
    per = np.array([[np.nan if v is None else v for v in binned(L, 1, SPLIT + 1)] for L in Ls])
    out['curve'][c] = [None if np.isnan(x) else float(x) for x in per.mean(0)]
    out['curve_s0'][c] = binned(Ls[0], SPLIT + 1, END + 1)
    out['step1'][c] = [float(L[0]) for L in Ls]
    te, vv = {}, {}
    for n in B + BX:
        ss = [0] if n in BX else [0, 1, 2]
        te[n] = [float(steps(runs[s], f'decay_N{n:06d}')[-TAIL:].mean()) for s in ss]
        vv[n] = [val(runs[s])[(f'decay_N{n:06d}', n)] for s in ss]
    out['train_end'][c], out['val'][c] = te, vv
    v0 = val(runs[0])
    out['val_stable'][c] = {k[1]: [val(r).get(k) for r in runs] for k in sorted(v0) if k[0] == 'stable'}
for c in ('A1 1e-3', 'A1 1e-4'):                              # paired within seed: + = A1 lower train loss
    g = [binned(raw['A2 1e-3'][s] - raw[c][s][:len(raw['A2 1e-3'][s])], 1, SPLIT + 1) for s in range(3)]
    out['gap'][c] = [None if any(x[i] is None for x in g) else float(np.mean([x[i] for x in g])) for i in range(len(centers))]
    out['gap_s0'][c] = binned(raw['A2 1e-3'][0] - raw[c][0], SPLIT + 1, END + 1)
s0 = json.loads((HERE/'val_step0.json').read_text())
out['val_step0'] = {'A0': s0['A0']['val_full'], 'R': [s0[f'R_s{s}']['val_full'] for s in range(3)]}
(HERE/'loss_summary.json').write_text(json.dumps(out, indent=1))
for c in CONDS:
    print(c, 'train_end', {n: round(float(np.mean(v)), 4) for n, v in out['train_end'][c].items()})
    print(c, 'val      ', {n: round(float(np.mean(v)), 5) for n, v in out['val'][c].items()})
print('gap(A2-A1 1e-3) last bins', [round(x, 4) for x in out['gap']['A1 1e-3'] if x is not None][-3:], [round(x, 4) for x in out['gap_s0']['A1 1e-3'] if x is not None][-3:])
