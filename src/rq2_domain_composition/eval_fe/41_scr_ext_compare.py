"""Scratch budget extension comparison (2026-11-14; Reed et al. HPT-style: Scratch trained to 2x/4x the CPT max budget).
Reads existing per-encoder summaries (never refits):
  results/final_encoder_evaluation/per_encoder/<key>/<task>/summary.csv           (Paderborn BA, CNC tool-macro MAE, McMaster cell-macro MAE)
  downstream_pilots/.../all72_process_stats_embedding + scr_ext_process_stats_embedding  (CNC 42-d stats + embedding)
Writes results/scr_ext/: long.csv (every encoder x metric), grid_<metric>.csv (corpus x {CPT N, Scratch N}),
pairs.csv (Scratch@kN vs CPT@N, k = 1, 2, 4, N = 1k..16k), ratio_summary.csv.
Point estimates only, single seed; sign convention: diff_good > 0 = Scratch better."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
OUT = FE / 'results/scr_ext'; OUT.mkdir(parents=True, exist_ok=True)
PE = RES / 'per_encoder'
CP = PRJ / 'downstream_pilots/cnc_milling/followup_rul_process'
CORP = ['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB']
CB = [1000, 2000, 4000, 8000, 16000]; SB = CB + [32000, 64000]
# metric name -> (reader(key) -> float, higher_is_better)
def summ(task, model, col):
    def f(k):
        p = PE / k / task / 'summary.csv'
        if not p.exists(): return np.nan
        s = pd.read_csv(p); return float(s.loc[s.model == model, col].iloc[0])
    return f
def stats42(k):
    for d in (CP / 'scr_ext_process_stats_embedding/per_encoder', CP / 'all72_process_stats_embedding/per_encoder'):
        p = d / k / 'per_tool.csv'
        if p.exists(): return float(pd.read_csv(p).MAE.mean())
    return np.nan
MET = {'paderborn_BA': (summ('paderborn', 'moment', 'balanced_accuracy'), True),
       'cnc_MAE_emb': (summ('cnc', 'moment', 'tool_macro_mae'), False),
       'cnc_MAE_cycle+emb': (summ('cnc', 'elapsed_cycle_plus_moment', 'tool_macro_mae'), False),
       'cnc_MAE_stats42+emb': (stats42, False),
       'mcmaster_MAE': (summ('mcmaster', 'moment', 'cell_macro_mae'), False)}
rows = []
for c in CORP:
    for arm, bud in (('CPT', CB), ('Scratch', SB)):
        for b in bud:
            k = f'{c}_{arm}@N{b:06d}'
            for m, (fn, _) in MET.items(): rows.append(dict(corpus=c, arm=arm, budget=b, key=k, metric=m, value=fn(k)))
for z in ('ZERO_BASE@N000000', 'ZERO_RANDOM@N000000'):
    for m, (fn, _) in MET.items(): rows.append(dict(corpus='-', arm=z.split('@')[0], budget=0, key=z, metric=m, value=fn(z)))
L = pd.DataFrame(rows); L.to_csv(OUT / 'long.csv', index=False)
pr = []
for m, (fn, hib) in MET.items():
    v = L[L.metric == m].set_index('key').value
    g = L[(L.metric == m) & (L.corpus != '-')].assign(col=lambda x: x.arm.str[0] + (x.budget // 1000).astype(str) + 'k').pivot(index='corpus', columns='col', values='value')
    g = g.loc[CORP, [f'C{b // 1000}k' for b in CB] + [f'S{b // 1000}k' for b in SB]]; g.to_csv(OUT / f'grid_{m}.csv')
    for c in CORP:
        for b in CB:
            for r in (1, 2, 4):
                kc, ks = f'{c}_CPT@N{b:06d}', f'{c}_Scratch@N{b * r:06d}'
                if ks not in v.index or np.isnan(v[ks]) or np.isnan(v[kc]): continue
                d = (v[ks] - v[kc]) * (1 if hib else -1)
                pr.append(dict(metric=m, corpus=c, cpt_budget=b, ratio=r, scratch_budget=b * r, cpt=v[kc], scratch=v[ks], diff_good=d, scratch_better=bool(d > 0)))
P = pd.DataFrame(pr); P.to_csv(OUT / 'pairs.csv', index=False)
S = P.groupby(['metric', 'ratio']).agg(n=('diff_good', 'size'), scratch_better=('scratch_better', 'sum'), mean_diff_good=('diff_good', 'mean')).reset_index()
S16 = P[P.cpt_budget == 16000].groupby(['metric', 'ratio']).agg(n16=('diff_good', 'size'), scratch_better16=('scratch_better', 'sum'), mean_diff_good16=('diff_good', 'mean')).reset_index()
S = S.merge(S16, on=['metric', 'ratio'], how='left'); S.to_csv(OUT / 'ratio_summary.csv', index=False)
pd.set_option('display.width', 250)
print(S.round(4).to_string(index=False))
for m in MET: print('\n==', m); print(pd.read_csv(OUT / f'grid_{m}.csv', index_col=0).round(4).to_string())
