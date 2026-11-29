#!/usr/bin/env python3
"""Build report_data.json for the results report.

Main analysis tasks: tep, sk_chemical, hydraulic_system (classification, macro-F1) and
appliances_energy, tetouan_power, coal_fired_boiler (forecasting, MSE). turning_chatter and
samyang are excluded from the main analysis (unstable decoder tuning; no model beats the
persistence baseline) and only summarized in the appendix.
Sources: appliances_energy from the extended-grid re-evaluation, every other task from the
Table 7 evaluation.
"""
import collections
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

S = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch')
MAIN = S/'eval_tuned/results/fb14112cabd84c55'
EXT = S/'eval_tuned_ext/results/458db89212175ec7'
SOURCE = {'appliances_energy': EXT, 'turning_chatter': EXT}      # all other tasks: MAIN
CLS = ['tep', 'sk_chemical', 'hydraulic_system']
FC = ['appliances_energy', 'tetouan_power', 'coal_fired_boiler']
EXCLUDED = ['turning_chatter', 'samyang']
B = [2000, 4000, 8000, 16000, 32000, 64000]


def src(task):
    return SOURCE.get(task, MAIN)


def load_rows(tasks):
    rows = []
    for t in tasks:
        for f in glob.glob(str(src(t)/'*'/'seed_*'/'*'/'results.json')):
            r = json.loads(Path(f).read_text())
            task = 'tetouan_power' if r['task'].startswith('tetouan') else r['task']
            if task != t:
                continue
            rows.append({'label': r['label'], 'head_seed': r['head_seed'], 'task': task,
                         **{k: r[k] for k in ['macro_f1', 'accuracy', 'mse', 'mae'] if k in r}})
    df = pd.DataFrame(rows)
    ps = df.groupby(['label', 'head_seed', 'task'], as_index=False)[['macro_f1', 'accuracy', 'mse', 'mae']].mean()

    def parse(l):
        m = re.match(r'(A1|A2)_lr([0-9e-]+)_s(\d)_N(\d+)', l)
        if m:
            return f'{m[1]} {m[2]}', int(m[3]), int(m[4])
        m = re.match(r'R_s(\d)', l)
        return ('R', int(m[1]), 0) if m else (l, -1, 0)
    ps[['cond', 'tseed', 'N']] = ps.label.apply(lambda l: pd.Series(parse(l)))
    return ps


def summary(ps, tasks):
    out = []
    for t in tasks:
        pm = 'macro_f1' if t in CLS or t == 'turning_chatter' else 'mse'
        sm = 'accuracy' if pm == 'macro_f1' else 'mae'
        for (c, n), g in ps[ps.task == t].groupby(['cond', 'N']):
            by = g.groupby('tseed')[[pm, sm]].mean()
            out.append({'task': t, 'cond': c, 'N': n, 'primary': pm, 'p_mean': by[pm].mean(),
                        'p_sd': by[pm].std(ddof=1) if len(by) > 1 else np.nan, 'n_tseed': len(by), 's_mean': by[sm].mean()})
    return pd.DataFrame(out)


def main():
    tasks = CLS + FC
    ps = load_rows(tasks + EXCLUDED)
    R = summary(ps, tasks + EXCLUDED)
    R.to_csv(S/'report/condition_budget_summary_report.csv', index=False)
    out = {'tasks': tasks, 'excluded': EXCLUDED, 'budgets': B, 'sources': {t: src(t).parent.parent.name + '/' + src(t).name for t in tasks + EXCLUDED},
           'table': {}, 'refs': {}, 'delta': {}, 'delta_sd': {}, 'delta_seed_agree': {}, 'wins': {}, 'sec_agree': {}, 'sens': {}}
    for t in tasks + EXCLUDED:
        r = R[R.task == t]
        out['table'][t] = {c: {int(n): [float(a), float(b) if b == b else None] for n, a, b in zip(r[r.cond == c].N, r[r.cond == c].p_mean, r[r.cond == c].p_sd)}
                           for c in ['A1 1e-3', 'A2 1e-3', 'A1 1e-4']}
        out['refs'][t] = {c: float(r[r.cond == c].p_mean.iloc[0]) for c in ['A0', 'v3_small', 'R']}
        out['refs'][t]['R_sd'] = float(r[r.cond == 'R'].p_sd.iloc[0])
        pm = r.primary.iloc[0]; sm = 'accuracy' if pm == 'macro_f1' else 'mae'; s = 1 if pm == 'macro_f1' else -1
        per = ps[ps.task == t].groupby(['cond', 'tseed', 'N'])[[pm, sm]].mean().reset_index()
        a = per[per.cond == 'A1 1e-3'].set_index(['tseed', 'N']); b = per[per.cond == 'A2 1e-3'].set_index(['tseed', 'N'])
        c = per[per.cond == 'A1 1e-4'].set_index(['tseed', 'N'])
        d = (s*(a[pm]-b[pm])).unstack('N'); d2 = (s*(a[sm]-b[sm])).unstack('N')
        out['delta'][t] = [float(d[n].mean()) for n in B]
        out['delta_sd'][t] = [float(d[n].std(ddof=1)) for n in B]
        out['delta_seed_agree'][t] = [int(max((d[n] > 0).sum(), (d[n] < 0).sum())) for n in B]
        out['sec_agree'][t] = int(sum(np.sign(d[n].mean()) == np.sign(d2[n].mean()) for n in B))
        a0 = per[per.cond == 'A0'][pm].mean()
        out.setdefault('seed_delta', {})[t] = {
            'A1-A2': {str(n): [float(s*(a.loc[(k, n), pm]-b.loc[(k, n), pm])) for k in (0, 1, 2)] for n in B},
            'A1-A0': {str(n): [float(s*(a.loc[(k, n), pm]-a0)) for k in (0, 1, 2)] for n in B},
            'A2-A0': {str(n): [float(s*(b.loc[(k, n), pm]-a0)) for k in (0, 1, 2)] for n in B},
            'A1b-A2': {str(n): [float(s*(c.loc[(k, n), pm]-b.loc[(k, n), pm])) for k in (0, 1, 2)] for n in B},
            'A1b-A0': {str(n): [float(s*(c.loc[(k, n), pm]-a0)) for k in (0, 1, 2)] for n in B}}
        out['sens'][t] = {'vs_A1': [float((s*(c[pm]-a[pm])).unstack('N')[n].mean()) for n in B],
                          'vs_A2': [float((s*(c[pm]-b[pm])).unstack('N')[n].mean()) for n in B]}
    for i, n in enumerate(B):
        out['wins'][n] = sum(out['delta'][t][i] > 0 for t in tasks)

    def val(d):
        v = {(r['phase'], r['step']): r['val_loss'] for r in map(json.loads, open(d/'logs/val_full.jsonl'))}
        return [v[(f'decay_N{b:06d}', b)] for b in B]
    out['val'] = {}
    for k in ['A1_sS_lr1e-4', 'A1_sS_lr1e-3', 'A2_sS_lr1e-3']:
        vs = [val(S/'train/runs/main'/k.replace('S', str(s))) for s in (0, 1, 2)]
        out['val'][k] = {'mean': list(np.mean(vs, 0)), 'sd': list(np.std(vs, 0, ddof=1))}

    def tuning_rows(roots, ts):
        rows = []
        for t in ts:
            for root in roots(t):
                for f in glob.glob(str(root/'*'/'tuning'/'*'/'tuning.json')):
                    x = json.loads(Path(f).read_text()); task = x['subtask'].split('_zone')[0]
                    if task != t:
                        continue
                    sel = [y for y in x['trials'] if y['lr'] == x['selected_lr'] and y['batch_size'] == x['selected_batch_size']][0]
                    rows.append({'task': task, 'label': Path(f).parents[2].name, 'lr': x['selected_lr'], 'bs': x['selected_batch_size'],
                                 'edge': x['selected_lr_at_grid_edge'], 'ep': sel['best_epoch'], 'hit': sel['hit_max_epochs']})
        return pd.DataFrame(rows)
    T_all = tuning_rows(lambda t: [src(t)], tasks + EXCLUDED)
    T7_all = tuning_rows(lambda t: [MAIN], ['appliances_energy', 'turning_chatter'])  # Table 7 grid, before the extended re-evaluation
    old = pd.read_csv(S/'eval/results/4b1bd35561425650/condition_budget_summary.csv')
    m_all = R[R.task.isin(tasks)].merge(old, on=['task', 'cond', 'N'], suffixes=('_new', '_old'))

    # suffix '' = all conditions; '_no1e4' = A1 1e-4 removed (for the report variant without the LR-sensitivity arm)
    for suf, keep in [('', lambda c: True), ('_no1e4', lambda c: c != 'A1 1e-4')]:
        T = T_all[~T_all.label.str.startswith('A1_lr1e-4')] if suf else T_all; Tm = T[T.task.isin(tasks)]
        T7 = T7_all[~T7_all.label.str.startswith('A1_lr1e-4')] if suf else T7_all
        out['tuning' + suf] = {'n': int(len(Tm)), 'edge': float(Tm.edge.mean()), 'hit': float(Tm.hit.mean()),
                               'n_models': {t: int(g.label.nunique()) for t, g in T.groupby('task')},
                               't7_edge': {t: float(g.edge.mean()) for t, g in T7.groupby('task')},
                               'per_task': {t: {'n': int(len(g)), 'lrs': {f'{k:g}': int(v) for k, v in sorted(g.lr.value_counts().items())},
                                                'edge': float(g.edge.mean()), 'hit': float(g.hit.mean()), 'ep_med': float(g.ep.median())}
                                            for t, g in T.groupby('task')}}
        m = m_all[m_all.cond.map(keep)]
        out['rank' + suf] = {}
        for t, g in m.groupby('task'):
            s = 1 if t in CLS else -1
            bn = g.loc[(s*g.p_mean_new).idxmax(), ['cond', 'N']].tolist(); bo = g.loc[(s*g.p_mean_old).idxmax(), ['cond', 'N']].tolist()
            out['rank' + suf][t] = {'rho': float(spearmanr(s*g.p_mean_new, s*g.p_mean_old).correlation), 'best_old': [bo[0], int(bo[1])], 'best_new': [bn[0], int(bn[1])]}
    out['wins_old'] = []
    for n in B:
        w = 0
        for t in tasks:
            r = old[old.task == t]; s = 1 if t in CLS else -1
            w += s*(r[(r.cond == 'A1 1e-3') & (r.N == n)].p_mean.iloc[0] - r[(r.cond == 'A2 1e-3') & (r.N == n)].p_mean.iloc[0]) > 0
        out['wins_old'].append(int(w))
    units = {}
    for t in ['tep', 'sk_chemical', 'turning_chatter', 'hydraulic_system']:
        s_ = json.loads((MAIN/'data'/t/'data.json').read_text())['splits']['test']; units[t] = {'windows': s_['n_windows'], 'groups': s_['n_groups']}
    out['units'] = units
    (S/'report/report_data.json').write_text(json.dumps(out, indent=1, default=float))
    print('wins', out['wins'], 'old', out['wins_old'])
    print('seed agree 3/3 cells:', sum(a == 3 for t in tasks for a in out['delta_seed_agree'][t]), 'of', 6*len(tasks))
    print('tuning edge %.1f%% hit %.1f%%' % (100*out['tuning']['edge'], 100*out['tuning']['hit']))


if __name__ == '__main__':
    main()
