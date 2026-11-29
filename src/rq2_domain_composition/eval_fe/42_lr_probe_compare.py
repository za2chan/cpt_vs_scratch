"""2026-11-17 RMB LR probe comparison. Reads existing outputs only (never refits):
  downstream: results/final_encoder_evaluation/per_encoder/<key>/<task>/summary.csv
  RMB val:    manufacturing_adaptation_strategy/runs/.../logs/val_rmb_model_N<N>.json (primary_mean3)
  Pile val:   manufacturing_adaptation_strategy/results/lr_probe/pile_val_loss.csv (07_eval_pile.py)
Writes results/lr_probe/{long.csv, table.md}. Point estimates, seed 0."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
OUT = FE / 'results/lr_probe'; OUT.mkdir(parents=True, exist_ok=True)
PE = RES / 'per_encoder'
MS = PRJ / 'manufacturing_adaptation_strategy'
RUNS = {('CPT', 1e-3): ('RMB_CPT', MS / 'runs/pilot4k/CPT_s0_lr1e-3'), ('CPT', 3e-4): ('RMB_CPT_lr3e-4', MS / 'runs/pilot4k/CPT_s0_lr3e-4'),
        ('CPT', 1e-4): ('RMB_CPT_lr1e-4', MS / 'runs/lr_probe/CPT_s0_lr1e-4'),
        ('Scratch', 1e-3): ('RMB_Scratch', MS / 'runs/pilot4k/SCR_s0_lr1e-3'), ('Scratch', 3e-4): ('RMB_Scratch_lr3e-4', MS / 'runs/pilot4k/SCR_s0_lr3e-4')}
TASKS = {'paderborn_BA': ('paderborn', 'moment', 'balanced_accuracy'), 'cnc_MAE': ('cnc', 'moment', 'tool_macro_mae'),
         'cnc_MAE_cycle+emb': ('cnc', 'elapsed_cycle_plus_moment', 'tool_macro_mae'), 'mcmaster_MAE': ('mcmaster', 'moment', 'cell_macro_mae')}
def summ(k, task, model, col):
    p = PE / k / task / 'summary.csv'
    if not p.exists(): return np.nan
    s = pd.read_csv(p); return float(s.loc[s.model == model, col].iloc[0])
pile = pd.read_csv(MS / 'results/lr_probe/pile_val_loss.csv') if (MS / 'results/lr_probe/pile_val_loss.csv').exists() else None
def pile_loss(init, lr, n):
    if pile is None: return np.nan
    if n == 0: q = pile[pile.corpus == 'ZERO_BASE'] if init == 'CPT' else pile.iloc[0:0]
    else: q = pile[(pile.corpus == 'RMB') & (pile.init == ('CPT' if init == 'CPT' else 'SCR')) & np.isclose(pile.peak_lr, lr) & (pile.N == n)]
    return float(q.pile_loss.iloc[0]) if len(q) else np.nan
rows = []
for (init, lr), (fam, run) in RUNS.items():
    for n in (0, 1000, 2000, 4000, 8000, 16000):
        if n == 0:
            k = 'ZERO_BASE@N000000' if init == 'CPT' else 'ZERO_RANDOM@N000000'
            v = run / 'logs/val_rmb_model_N000000.json'
        else:
            k = f'{fam}@N{n:06d}'; v = run / f'logs/val_rmb_model_N{n:06d}.json'
        r = dict(init=init, peak_lr=lr, N=n, key=k,
                 rmb_val_mean3=json.loads(v.read_text())['primary_mean3'] if v.exists() else np.nan,
                 pile_val=pile_loss(init, lr, n))
        for m, a in TASKS.items(): r[m] = summ(k, *a)
        if n and np.isnan(r['paderborn_BA']) and np.isnan(r['rmb_val_mean3']): continue
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT / 'long.csv', index=False)
md = ['# RMB LR probe (seed 0; N=0 rows = public small / random init)', '',
      '↑ paderborn_BA; ↓ everything else', '', df.drop(columns='key').round(4).to_string(index=False)]
(OUT / 'table.md').write_text('\n'.join(md) + '\n')
print(df.drop(columns='key').round(4).to_string(index=False))
