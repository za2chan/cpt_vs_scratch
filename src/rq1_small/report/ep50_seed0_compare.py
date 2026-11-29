#!/usr/bin/env python3
"""Seed-0 comparison of classification decoders with a 10- and a 50-epoch cap on hydraulic_system and
sk_chemical. Three evaluations of the same 27 encoders:
  '10'  eval_tuned          Table 7, DataLoader shuffle (the results in the report)
  '10g' eval_tuned_ep10gpu  same code as ep50 (GPU-resident features, torch.randperm shuffle), 10 epochs
  '50'  eval_tuned_ep50     that code, 50 epochs
'50' - '10g' isolates the epoch cap; '10g' - '10' is the effect of the code change alone.
Reports test macro-F1 per model, paired block-bootstrap 95% intervals for condition differences under
each evaluation and for the per-model differences above, and the tuning records (selected LR / batch,
best epoch, how often the cap was the best epoch).
Same blocks and draw procedure as bootstrap_ci.py; one draw per subtask is shared by all evaluations.
Writes ep50_seed0_compare.json (sign: + = first model better)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as BC                                     # noqa: E402

S = BC.S
EP50 = next(p for p in (S/'eval_tuned_ep50/results').iterdir() if p.is_dir())   # the only non-smoke namespace
EP10 = next(p for p in (S/'eval_tuned_ep10gpu/results').iterdir() if p.is_dir())
ROOTS = {'10': BC.MAIN, '10g': EP10, '50': EP50}
TASKS = ['hydraulic_system', 'sk_chemical']
NS = [2000, 4000, 8000, 16000, 32000, 64000, 76700, 96000]
ARMS = {'A1 1e-3': 'A1_lr1e-3', 'A2 1e-3': 'A2_lr1e-3', 'A1 1e-4': 'A1_lr1e-4'}
LABELS = ['A0', 'v3_small', 'R_s0'] + [f'{a}_s0_N{n}' for a in ARMS.values() for n in NS]
COMPS = [('A1 1e-3', 'A2 1e-3'), ('A1 1e-3', 'A0'), ('A2 1e-3', 'A0'), ('A1 1e-4', 'A2 1e-3'), ('A1 1e-4', 'A0')]
HS = (42, 43, 44)


def lab(c, n):
    return 'A0' if c == 'A0' else f'{ARMS[c]}_s0_N{n}'


def tuning(root, label, subtask):
    t = json.loads((root/label/'tuning'/subtask/'tuning.json').read_text())
    heads = [json.loads((root/label/f'seed_{h}'/subtask/'results.json').read_text()) for h in HS]
    return {'lr': t['selected_lr'], 'bs': t['selected_batch_size'], 'edge': t['selected_lr_at_grid_edge'],
            'best_epoch': [r['head_best_epoch'] for r in heads], 'epochs_run': [r['head_epochs_run'] for r in heads],
            'hit_cap': [r['head_hit_max_epochs'] for r in heads], 'f1_reported': float(np.mean([r['macro_f1'] for r in heads])),
            'trials_hit_cap': float(np.mean([x.get('hit_max_epochs', False) for x in t['trials']]))}


def cap10_from_ep50(root, label, subtask):
    """Selection the 50-epoch code would have made with a 10-epoch cap. Classification uses a constant LR,
    so a 10-epoch run is the first min(stop, 10) epochs of the 50-epoch run: best validation macro-F1 over
    epochs 1..10 per trial, then the same grid-order argmax (ties keep the smaller LR / batch)."""
    t = json.loads((root/label/'tuning'/subtask/'tuning.json').read_text())
    best = None
    for x in t['trials']:
        h = [e for e in x.get('history', []) if e['epoch'] <= 10]
        if not h:
            continue
        e = max(h, key=lambda e: (e['val_macro_f1'], -e['epoch']))
        if best is None or e['val_macro_f1'] > best['val']:
            best = {'lr': x['lr'], 'bs': x['batch_size'], 'val': e['val_macro_f1'], 'epoch': e['epoch']}
    sel = next(x for x in t['trials'] if x['lr'] == t['selected_lr'] and x['batch_size'] == t['selected_batch_size'])
    return {'cap10': best, 'cap50': {'lr': sel['lr'], 'bs': sel['batch_size'], 'val': sel['val_score'], 'epoch': sel['best_epoch']},
            'same_config': (best['lr'], best['bs']) == (sel['lr'], sel['batch_size'])}


def main():
    p = json.loads((BC.MAIN.parent.parent/'protocol.json').read_text())
    rng = np.random.default_rng(BC.SEED)
    out = {'namespaces': {k: v.name for k, v in ROOTS.items()}, 'point': {}, 'tuning': {}, 'ci': {}, 'delta': {}}
    for task in TASKS:
        (subtask, ds, meta, kind), = list(BC.E.prepare_task(task, p))
        test = ds['test']
        _, blk = np.unique(np.array([g for g, _ in test._index]), return_inverse=True); k = meta['num_classes']
        nb = blk.max() + 1
        W = rng.multinomial(nb, np.full(nb, 1/nb), size=BC.N_BOOT).astype(float)
        pt, bt = {cap: {} for cap in ROOTS}, {cap: {} for cap in ROOTS}
        out['tuning'][task] = {cap: {} for cap in ROOTS}
        for cap, root in ROOTS.items():
            for label in LABELS:
                pp, bb = [], []
                for h in HS:
                    pb, y = BC.per_block('classification', blk, k, root, label, h, subtask)
                    pp.append(BC.score(kind, k, pb.sum(0))); bb.append(BC.score(kind, k, W @ pb))
                pt[cap][label] = float(np.mean(pp)); bt[cap][label] = np.mean(bb, 0)
                tu = tuning(root, label, subtask)
                if abs(tu['f1_reported'] - pt[cap][label]) > 1e-9:
                    raise ValueError(f'{cap} {label} {subtask}: recomputed F1 {pt[cap][label]} != reported {tu["f1_reported"]}')
                out['tuning'][task][cap][label] = tu
        ci = lambda a, b, cap_a, cap_b: [pt[cap_a][a] - pt[cap_b][b], *map(float, np.percentile(bt[cap_a][a] - bt[cap_b][b], [2.5, 97.5]))]
        out['point'][task] = pt
        out['ci'][task] = {cap: {f'{a}|{b}': {str(n): ci(lab(a, n), lab(b, n), cap, cap) for n in NS} for a, b in COMPS} for cap in ROOTS}
        out['delta'][task] = {f'{a}-{b}': {label: ci(label, label, a, b) for label in LABELS} for a, b in [('50', '10g'), ('10g', '10'), ('50', '10')]}
        out.setdefault('same_code_val', {})[task] = {label: cap10_from_ep50(EP50, label, subtask) for label in LABELS}
        print(task, flush=True)
        for label in LABELS:
            d = out['delta'][task]['50-10g'][label]; tu = out['tuning'][task]
            print(f'  {label:22s} ' + '  '.join(f'{c} {pt[c][label]:.4f} (lr {tu[c][label]["lr"]:g}, ep {tu[c][label]["best_epoch"]})' for c in ROOTS) +
                  f'  50-10g {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]', flush=True)
    (Path(__file__).resolve().parent/'ep50_seed0_compare.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
