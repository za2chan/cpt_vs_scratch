#!/usr/bin/env python3
"""Paired block-bootstrap confidence intervals for condition differences on the test sets.

Blocks: classification = the test split's groups (TEP run, SK segment, Turning file, Hydraulic
cycle); forecasting = consecutive time blocks of `horizon` forecast origins
(block = (start - first start) // horizon). Blocks are drawn with replacement, the same draw is
applied to every model of a subtask (paired), and for each draw a condition's score is the mean
over its models (3 training seeds x 3 head seeds; A0 / v3_small: 3 head seeds). Tetouan's three
zones share timestamps, so they share the draw and their scores are averaged per draw.
Metrics are recomputed from saved test predictions: macro-F1 from per-block confusion matrices
(zero_division=0 over all classes, as in evaluation), MSE from per-block squared-error sums.

Usage: bootstrap_ci.py OUT.json [--ext RESULTS_DIR]   (--ext: use that results dir for
appliances_energy and turning_chatter, i.e. the extended-grid re-evaluation)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

S = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch')
sys.path.insert(0, str(S/'eval_tuned'))
import run_eval_tuned as E                                   # noqa: E402  (data loaders only)

MAIN = S/'eval_tuned/results/fb14112cabd84c55'
EXT_TASKS = {'appliances_energy', 'turning_chatter'}
B = [2000, 4000, 8000, 16000, 32000, 64000]
CLS = ['tep', 'sk_chemical', 'turning_chatter', 'hydraulic_system']
FC = ['samyang', 'appliances_energy', 'tetouan_power', 'coal_fired_boiler']
N_BOOT, SEED = 2000, 20261102


def labels():
    out = {'A0': ['A0'], 'v3_small': ['v3_small'], 'R': [f'R_s{s}' for s in range(3)]}
    for c, (arm, lr) in {'A1 1e-3': ('A1', '1e-3'), 'A2 1e-3': ('A2', '1e-3'), 'A1 1e-4': ('A1', '1e-4')}.items():
        for n in B:
            out[(c, n)] = [f'{arm}_lr{lr}_s{s}_N{n}' for s in range(3)]
    return out


def block_ids(p):
    """subtask -> (kind, block id per test window, n classes or horizon)."""
    out = {}
    for task in CLS + FC:
        for subtask, ds, meta, kind in E.prepare_task(task, p):
            test = ds['test']
            if kind == 'classification':
                g = np.array([gid for gid, _ in test._index])
                _, b = np.unique(g, return_inverse=True)
                out[subtask] = (kind, b, meta['num_classes'])
            else:
                st = np.asarray(test.starts)
                if hashlib.sha256(st.tobytes()).hexdigest() != meta['splits']['test']['starts_sha256']:
                    raise ValueError(f'{subtask}: test starts differ from evaluation')
                out[subtask] = (kind, (st - st.min()) // test.horizon, test.horizon)
            print(f'blocks {subtask}: {len(out[subtask][1])} windows, {out[subtask][1].max()+1} blocks', flush=True)
    return out


def per_block(kind, blk, k, root, label, seed, subtask):
    d = root/label/f'seed_{seed}'/subtask
    pred, y = np.load(d/'predictions.npy'), np.load(d/'ground_truth.npy')
    nb = blk.max() + 1
    if len(pred) != len(blk):
        raise ValueError(f'{d}: {len(pred)} predictions vs {len(blk)} blocks')
    if kind == 'classification':
        cell = blk * k * k + y.astype(np.int64) * k + pred.astype(np.int64)
        return np.bincount(cell, minlength=nb*k*k).reshape(nb, k*k).astype(np.float64), y
    sq = ((pred.astype(np.float64) - y) ** 2).reshape(len(y), -1)
    return np.stack([np.bincount(blk, weights=sq.sum(1), minlength=nb),
                     np.bincount(blk, weights=np.full(len(y), sq.shape[1], float), minlength=nb)], 1), y


def score(kind, k, agg):
    """agg: [..., k*k] confusion or [..., 2] (sse, count) -> macro-F1 or MSE."""
    if kind == 'classification':
        cm = agg.reshape(*agg.shape[:-1], k, k)
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        fp, fn = cm.sum(-2) - tp, cm.sum(-1) - tp
        den = 2*tp + fp + fn
        f1 = np.divide(2*tp, den, out=np.zeros_like(tp), where=den > 0)
        return f1.mean(-1)
    return agg[..., 0] / agg[..., 1]


def main():
    a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('--ext', default=None)
    args = a.parse_args()
    p = json.loads((MAIN.parent.parent/'protocol.json').read_text())
    blocks = block_ids(p)
    L = labels()
    rng = np.random.default_rng(SEED)
    draws = {}                                                  # one draw per block structure
    point, boot = {}, {}                                        # (task, cond) -> float / [N_BOOT]
    check = []
    for subtask, (kind, blk, k) in blocks.items():
        task = 'tetouan_power' if subtask.startswith('tetouan') else subtask
        root = Path(args.ext) if (args.ext and task in EXT_TASKS) else MAIN
        nb = blk.max() + 1
        key = (task, nb)
        if key not in draws:
            draws[key] = rng.multinomial(nb, np.full(nb, 1/nb), size=N_BOOT).astype(np.float64)
        W = draws[key]
        y_ref = None
        for cond, labs in L.items():
            pts, bts = [], []
            for lab in labs:
                for hs in (42, 43, 44):
                    pb, y = per_block(kind, blk, k, root, lab, hs, subtask)
                    if y_ref is None:
                        y_ref = y
                    elif not np.array_equal(y, y_ref):
                        raise ValueError(f'{subtask} {lab}: ground truth differs between models')
                    s0 = float(score(kind, k, pb.sum(0)))
                    r = json.loads((root/lab/f'seed_{hs}'/subtask/'results.json').read_text())
                    check.append(abs(s0 - r['macro_f1' if kind == 'classification' else 'mse']))
                    pts.append(s0); bts.append(score(kind, k, W @ pb))
            pk = (task, cond)
            point.setdefault(pk, []).append(np.mean(pts)); boot.setdefault(pk, []).append(np.mean(bts, 0))
        print(f'done {subtask} ({root.name})', flush=True)
    print(f'max |recomputed - saved| metric = {max(check):.2e}')
    point = {k: float(np.mean(v)) for k, v in point.items()}   # average Tetouan zones
    boot = {k: np.mean(v, 0) for k, v in boot.items()}
    comps = [('A1 1e-3', 'A2 1e-3'), ('A1 1e-4', 'A1 1e-3'), ('A1 1e-4', 'A2 1e-3'),
             ('A1 1e-3', 'A0'), ('A2 1e-3', 'A0'), ('A1 1e-4', 'A0')]
    res = {'n_boot': N_BOOT, 'seed': SEED, 'blocks': {t: int(b.max()+1) for t, (_, b, _) in blocks.items()},
           'sources': {t: (Path(args.ext).name if (args.ext and t in EXT_TASKS) else MAIN.name) for t in CLS + FC},
           'cells': {}, 'comparisons': {}}
    for t in CLS + FC:
        sgn = 1 if t in CLS else -1
        res['cells'][t] = {f'{c[0]}|{c[1]}' if isinstance(c, tuple) else c:
                           [point[(t, c)], *map(float, np.percentile(boot[(t, c)], [2.5, 97.5]))] for c in L}
        for x, z in comps:
            row = []
            for n in B:
                kx = (x, n); kz = (z, n) if z != 'A0' else 'A0'
                d = sgn * (boot[(t, kx)] - boot[(t, kz)]); d0 = sgn * (point[(t, kx)] - point[(t, kz)])
                lo, hi = np.percentile(d, [2.5, 97.5])
                row.append({'N': n, 'delta': float(d0), 'lo': float(lo), 'hi': float(hi), 'p_better': float((d > 0).mean())})
            res['comparisons'].setdefault(f'{x} vs {z}', {})[t] = row
    Path(args.out).write_text(json.dumps(res, indent=1))
    main_c = res['comparisons']['A1 1e-3 vs A2 1e-3']
    print('\nA1 1e-3 - A2 1e-3 (+ = A1 better): delta [95% CI]  * = CI excludes 0')
    for t in CLS + FC:
        print('  %-18s' % t + '  '.join(f"{r['delta']:+.4f}[{r['lo']:+.4f},{r['hi']:+.4f}]{'*' if r['lo'] > 0 or r['hi'] < 0 else ' '}" for r in main_c[t]))


if __name__ == '__main__':
    main()
