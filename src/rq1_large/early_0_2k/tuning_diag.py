#!/usr/bin/env python3
"""Diagnose head-tuning selection instability across all tuning.json files (read-only on NFS)."""
import json, os, sys, glob, math, csv, statistics as st
from collections import defaultdict

LIST = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
paths = [l.strip() for l in open(LIST) if l.strip()]
paths += glob.glob('/workspace/jaechan_lee/runs/*/eval_results/eval_tuned/*/tuning/*/tuning.json')
ROOT = '/mnt/workspace/jaechan_lee/'

rows = []
for p in paths:
    fp = p if p.startswith('/') else ROOT + p
    try:
        d = json.load(open(fp))
    except Exception as e:
        continue
    trials = d.get('trials') or []
    if not trials or 'val_score' not in trials[0]:
        continue
    task = d.get('subtask') or os.path.basename(os.path.dirname(fp))
    kind = d.get('kind')
    model_dir = os.path.dirname(os.path.dirname(os.path.dirname(fp)))  # .../eval_tuned/<label>
    label = os.path.basename(model_dir)
    sel_lr, sel_bs = d.get('selected_lr'), d.get('selected_batch_size')
    for t in trials:
        t.setdefault('batch_size', t.get('bs', t.get('head_batch_size', 0)))
        t.setdefault('lr', t.get('head_lr'))
    if sel_bs is None:
        sel_bs = d.get('selected_bs', 0)
    trials = [t for t in trials if t.get('lr') is not None]
    if not trials:
        continue
    tr = {(t['lr'], t['batch_size']): t for t in trials}
    sel = tr.get((sel_lr, sel_bs))
    if sel is None:
        continue
    vals = sorted((t['val_score'] for t in trials), reverse=True)
    # "stable" trials: best epoch >= 2 (not a lucky first-epoch peak)
    stable = [t for t in trials if t.get('best_epoch', 99) >= 2]
    best_stable = max(stable, key=lambda t: t['val_score']) if stable else None
    # test results across head seeds
    tests, metric = [], None
    for sd in sorted(glob.glob(os.path.join(model_dir, 'seed_*', task, 'results.json'))):
        try:
            r = json.load(open(sd))
        except Exception:
            continue
        for m in ('mse', 'macro_f1', 'f1_macro'):
            if m in r:
                metric = m; tests.append(r[m]); break
    rows.append({
        'path': model_dir.replace(ROOT, ''),
        'label': label, 'task': task, 'kind': kind,
        'sel_lr': sel_lr, 'sel_bs': sel_bs, 'sel_best_epoch': sel.get('best_epoch'),
        'sel_val': sel['val_score'],
        'fragile': int(sel.get('best_epoch', 99) <= 1),
        'second_val': vals[1] if len(vals) > 1 else float('nan'),
        'gap_to_2nd': sel['val_score'] - (vals[1] if len(vals) > 1 else float('nan')),
        'best_stable_lr': best_stable['lr'] if best_stable else None,
        'best_stable_bs': best_stable['batch_size'] if best_stable else None,
        'best_stable_val': best_stable['val_score'] if best_stable else float('nan'),
        'gap_sel_minus_stable': sel['val_score'] - (best_stable['val_score'] if best_stable else float('nan')),
        'test_metric': metric, 'n_test_seeds': len(tests),
        'test_mean': st.mean(tests) if tests else float('nan'),
        'test_sd': st.stdev(tests) if len(tests) > 1 else float('nan'),
        'trials': {f"{t['lr']}|{t['batch_size']}": t['val_score'] for t in trials},
    })

# dedupe identical model dirs (find list + glob may overlap)
seen, uniq = set(), []
for r in rows:
    k = (r['path'], r['task'])
    if k not in seen:
        seen.add(k); uniq.append(r)
rows = uniq

cols = [c for c in rows[0].keys() if c != 'trials'] if rows else []
with open(os.path.join(OUT, 'tuning_selection_all.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)

print(f'N tuning records: {len(rows)}')
print('\n== Per task: fragile selections (selected config peaked at epoch 1) ==')
print(f"{'task':18s} {'kind':14s} {'n':>5s} {'fragile':>8s} {'frac':>6s} | test_sd fragile vs stable (median) | median gap sel-stable(val)")
bytask = defaultdict(list)
for r in rows:
    bytask[r['task']].append(r)
for t, rs in sorted(bytask.items()):
    fr = [r for r in rs if r['fragile']]
    nf = [r for r in rs if not r['fragile']]
    def med(xs):
        xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
        return st.median(xs) if xs else float('nan')
    print(f"{t:18s} {rs[0]['kind'] or '':14s} {len(rs):5d} {len(fr):8d} {len(fr)/len(rs):6.2f} | "
          f"{med([r['test_sd'] for r in fr]):.4f} vs {med([r['test_sd'] for r in nf]):.4f} | "
          f"{med([r['gap_sel_minus_stable'] for r in fr]):+.4f}")

print('\n== Selected-LR distribution per task ==')
for t, rs in sorted(bytask.items()):
    c = defaultdict(int)
    for r in rs:
        c[r['sel_lr']] += 1
    print(f"{t:18s} " + '  '.join(f"{k:g}:{v}" for k, v in sorted(c.items(), key=lambda x: x[0] or 0)))

# Replicate noise: same weights evaluated twice (vanilla / step0) -> per-config val noise and selection agreement
print('\n== Same-weight replicates (vanilla-equivalent labels) ==')
groups = defaultdict(list)
for r in rows:
    L = r['label'].lower()
    size = 'large' if 'large' in r['path'].lower() or 'large' in L else ('base' if 'base' in L else 'small')
    if 'vanilla' in L or L.endswith('_step0') or L.endswith('step0_vanilla'):
        groups[(size, r['task'])].append(r)
rep_lines = []
for (size, t), rs in sorted(groups.items()):
    if len(rs) < 2:
        continue
    print(f"-- {size} / {t}: {len(rs)} replicates")
    for r in rs:
        print(f"   {r['path'][:90]:90s} sel={r['sel_lr']:g}/{r['sel_bs']} ep{r['sel_best_epoch']} val={r['sel_val']:.4f} test={r['test_mean']:.4f}±{r['test_sd']:.4f}")
    keys = set.intersection(*[set(r['trials']) for r in rs])
    diffs = []
    for k in keys:
        v = [r['trials'][k] for r in rs]
        diffs.append((k, max(v) - min(v)))
    diffs.sort(key=lambda x: -x[1])
    print('   largest per-config val spread:', ', '.join(f"{k}:{d:.4f}" for k, d in diffs[:4]),
          '| median spread:', f"{st.median([d for _, d in diffs]):.4f}")
    for r in rs:
        rep_lines.append({'size': size, 'task': t, 'path': r['path'], 'sel_lr': r['sel_lr'], 'sel_bs': r['sel_bs'],
                          'sel_best_epoch': r['sel_best_epoch'], 'sel_val': r['sel_val'],
                          'test_mean': r['test_mean'], 'test_sd': r['test_sd']})
if rep_lines:
    with open(os.path.join(OUT, 'tuning_replicates.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rep_lines[0].keys())); w.writeheader(); w.writerows(rep_lines)
print('\nWrote', OUT)
