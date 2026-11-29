#!/usr/bin/env python3
"""Summarize one evaluation namespace.

Tetouan zones are averaged per (label, head seed) before any statistics. Writes
per_seed.csv (label x head seed x task), summary.csv (mean/std over head seeds) and
cost.csv (extraction seconds, head seconds, cache bytes per label x subtask).
With --pair A B, also writes paired_<A>_minus_<B>.csv: raw metric A - B per head seed.
For mse/mae/rmse a negative value means A is better; for accuracy/F1 a positive value.
"""
import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
METRICS = ['accuracy', 'macro_f1', 'weighted_f1', 'mse', 'mae', 'rmse']


def load(base):
    rows = []
    for f in base.glob('*/seed_*/*/results.json'):
        r = json.loads(f.read_text())
        rows.append({'label': r['label'], 'head_seed': r['head_seed'], 'subtask': r['task'],
                     'task': 'tetouan_power' if r['task'].startswith('tetouan_power_zone') else r['task'],
                     'extract_seconds': sum(r['extract_seconds'].values()), 'cache_bytes': r['cache_bytes'],
                     'head_seconds': r['head_seconds'],
                     **{m: r[m] for m in METRICS if m in r}})
    if not rows:
        raise SystemExit(f'No completed results under {base}')
    return pd.DataFrame(rows)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('namespace')
    a.add_argument('--smoke', action='store_true')
    a.add_argument('--pair', nargs=2, metavar=('A', 'B'))
    args = a.parse_args()
    base = ROOT/('smoke_results' if args.smoke else 'results')/args.namespace
    df = load(base)
    tet = df[df.task == 'tetouan_power']
    if len(tet) and (tet.groupby(['label', 'head_seed']).size() != 3).any():
        raise SystemExit('Incomplete Tetouan group: need all 3 zones')
    metrics = [m for m in METRICS if m in df]
    per_seed = df.groupby(['label', 'head_seed', 'task'], as_index=False)[metrics].mean()
    summary = per_seed.groupby(['task', 'label'])[metrics].agg(['mean', 'std', 'count'])
    cost = df.drop_duplicates(['label', 'subtask', 'head_seed']).groupby(['label', 'subtask']).agg(
        extract_seconds=('extract_seconds', 'first'), cache_gb=('cache_bytes', lambda b: b.iloc[0]/1e9),
        head_seconds_mean=('head_seconds', 'mean'), head_seeds=('head_seed', 'nunique'))
    per_seed.to_csv(base/'per_seed.csv', index=False)
    summary.to_csv(base/'summary.csv')
    cost.to_csv(base/'cost.csv')
    print(summary.to_string())
    totals = cost.groupby('label').agg(extract_min=('extract_seconds', lambda s: s.sum()/60),
                                       cache_gb=('cache_gb', 'sum'),
                                       head_min_per_seed=('head_seconds_mean', lambda s: s.sum()/60))
    print('\nCost per label (all subtasks):'); print(totals.round(2).to_string())
    if args.pair:
        A, B = args.pair
        wide = per_seed[per_seed.label.isin([A, B])].pivot_table(index=['head_seed', 'task'], columns='label', values=metrics)
        diff = pd.DataFrame({m: wide[(m, A)] - wide[(m, B)] for m in metrics if (m, A) in wide and (m, B) in wide})
        out = base/f'paired_{A}_minus_{B}.csv'
        diff.to_csv(out)
        print(f'\nPaired {A} - {B} (mean over head seeds):'); print(diff.groupby('task').mean().to_string())
        print(f'Wrote {out}')


if __name__ == '__main__':
    main()
