#!/usr/bin/env python3
"""Summarize LR-pilot runs: full val loss at the stable state and after decay, pre-clip
gradient-norm distribution, clipping rate per phase of training, and speed."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
pilot = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'runs'/'pilot'


def jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


rows = []
for run in sorted(pilot.glob('*_s*_lr*')):
    ident = json.loads((run/'run.json').read_text())
    steps = jsonl(run/'logs'/'steps_stable.jsonl') + jsonl(run/'logs'/'steps_decay_N011780.jsonl')
    val = {(r['phase'], r['step']): r['val_loss'] for r in jsonl(run/'logs'/'val_full.jsonl')}
    gn = np.array([r['grad_norm'] for r in steps]) if steps else np.array([np.nan])
    clipped = np.array([r['clipped'] for r in steps]) if steps else np.array([False])
    bands = [(0, 500), (500, 2000), (2000, 10602), (10602, 11780)]
    band_rate = [float(clipped[lo:hi].mean()) if len(clipped) > lo else float('nan') for lo, hi in bands]
    sub = [(r['step'] + 1, r['val_subset']) for r in steps if 'val_subset' in r]
    rows.append({'run': run.name, 'arm': ident['identity']['arm'], 'lr': ident['identity']['peak_lr'],
                 'host': ident['host'].split('-')[0], 'steps': len(steps),
                 'val_10602': val.get(('stable', 10602)), 'val_11780': val.get(('decay_N011780', 11780)),
                 'gn_p50': float(np.median(gn)), 'gn_p90': float(np.percentile(gn, 90)), 'gn_p99': float(np.percentile(gn, 99)),
                 'clip_rate': float(clipped.mean()), 'clip_by_band': band_rate,
                 'loss_last100': float(np.mean([r['loss'] for r in steps[-100:]])) if steps else None,
                 'sec_per_step': float(np.median([r['sec'] for r in steps[50:]])) if len(steps) > 60 else None,
                 'val_subset_curve': sub, 'done': (run/'models'/'model_N011780.pth').exists()})

fmt = lambda v: '   -    ' if v is None else f'{v:.6f}'
print(f"{'run':<18}{'host':<10}{'steps':>6}  {'val@10602':>10}  {'val@11780':>10}  {'gn p50/p90/p99':>18}  {'clip%':>6}  clip% by steps [0,500) [500,2k) [2k,10.6k) decay")
for r in rows:
    print(f"{r['run']:<18}{r['host']:<10}{r['steps']:>6}  {fmt(r['val_10602']):>10}  {fmt(r['val_11780']):>10}  "
          f"{r['gn_p50']:5.2f}/{r['gn_p90']:5.2f}/{r['gn_p99']:5.2f}  {100*r['clip_rate']:6.1f}  "
          + '  '.join(f'{100*x:5.1f}' for x in r['clip_by_band']))
for arm in ('A1', 'A2'):
    done = [r for r in rows if r['arm'] == arm and r['val_11780'] is not None]
    if done:
        best = min(done, key=lambda r: r['val_11780'])
        lrs = sorted(r['lr'] for r in rows if r['arm'] == arm)
        edge = ' (at the edge of the grid: extend)' if best['lr'] in (lrs[0], lrs[-1]) else ''
        print(f'{arm}: best peak LR {best["lr"]:g} by val@11780 = {best["val_11780"]:.6f}{edge}')
(pilot/'pilot_summary.json').write_text(json.dumps(rows, indent=1))
print(f'wrote {pilot/"pilot_summary.json"}')
