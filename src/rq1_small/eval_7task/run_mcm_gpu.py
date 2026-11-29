"""
Fast GPU-accelerated Ridge evaluation on McMaster Tesla 2170 Battery SOC (exact same SVD formula as fe_heads.mcmaster, float64 on GPU).
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PRJ = Path('/mnt/workspace/jaechan_lee/project')
FE = PRJ / 'final_encoder_evaluation'
OUT_DIR = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')

W = pd.read_csv(FE / 'task_data/mcmaster/units.csv')
A = W[['v_last', 'v_mean']].to_numpy(dtype=np.float64)
s = W.soc_pct.to_numpy(dtype=np.float64)
MC_ALPHAS = [float(10 ** k) for k in np.arange(-3, 5.01, 0.5)]
MC_CELLS = ['m1000', 'm448-N', 'm80']

# Also evaluate A_voltage baseline (2 features)
def eval_mcmaster_gpu(featfn, names):
    rows, P, T = [], [], {}
    for c in MC_CELLS:
        part = W[f'part_fold_{c}'].to_numpy()
        fi, vi, ti = (np.nonzero(part == q)[0] for q in ('fit', 'val', 'test'))
        s_fi = torch.from_numpy(s[fi]).cuda()
        s_vi = torch.from_numpy(s[vi]).cuda()
        s_ti = s[ti]
        ym = float(s[fi].mean())
        for n in names:
            F = torch.from_numpy(featfn(n, c)).cuda()
            mu = F[fi].mean(0)
            sd = F[fi].std(0, unbiased=False)
            sd[sd == 0] = 1.0
            Z = (F - mu) / sd
            U_, sv, Vh = torch.linalg.svd(Z[fi], full_matrices=False)
            Uy = U_.T @ (s_fi - ym)
            tr = []
            for a in MC_ALPHAS:
                w = Vh.T @ (sv / (sv ** 2 + a) * Uy)
                val_mae = float(torch.abs(Z[vi] @ w + ym - s_vi).mean().item())
                tr.append({'alpha': a, 'val_mae': val_mae})
            bi = 0
            for j, t in enumerate(tr):
                if t['val_mae'] <= tr[bi]['val_mae'] + 1e-12:
                    bi = j
            a = tr[bi]['alpha']
            w = Vh.T @ (sv / (sv ** 2 + a) * Uy)
            p = (Z[ti] @ w + ym).cpu().numpy()
            e = p - s_ti
            rows.append({'model': n, 'cell_id': c, 'mae': float(np.mean(np.abs(e))), 'rmse': float(np.sqrt(np.mean(e ** 2))),
                         'r2': float(1 - np.sum(e ** 2) / np.sum((s_ti - s_ti.mean()) ** 2)), 'bias': float(e.mean()),
                         'out_of_range_rate': float(np.mean((p < 0) | (p > 100))), 'n': len(ti), 'alpha': a})
            P.append(pd.DataFrame({'model': n, 'window_id': W.window_id.values[ti], 'record_id': W.record_id.values[ti], 'cell_id': c, 'y': s_ti, 'pred': p}))
    PG = pd.DataFrame(rows)
    PP = pd.concat(P)
    S = []
    for n in names:
        d = PG[PG.model == n]
        pp = PP[PP.model == n]
        S.append({'model': n, 'cell_macro_mae': d.mae.mean(), 'pooled_mae': float(np.mean(np.abs(pp.pred - pp.y))),
                  'cell_macro_rmse': d.rmse.mean(), 'cell_macro_r2': d.r2.mean(),
                  'out_of_range_prediction_rate': float(np.mean((pp.pred < 0) | (pp.pred > 100))),
                  **{f'mae_{c}': float(d.mae[d.cell_id == c].iloc[0]) for c in MC_CELLS}})
    return PP, PG, pd.DataFrame(S)

t0 = time.time()
all_rows = []
preds_moment = {}

# Voltage-only baseline
PP0, PG0, S0 = eval_mcmaster_gpu(lambda n, c: A, ['voltage_summary_only'])
for r in S0.to_dict('records'):
    all_rows.append({'key': 'BASELINE_A', **r})

files = sorted((OUT_DIR / 'mcm_emb').glob('*.npz'))
for idx, f in enumerate(files):
    key = f.stem
    Z = np.load(f)
    def featfn(n, c):
        v = Z[f'v_{c}'].astype(np.float64)
        i = Z[f'i_{c}'].astype(np.float64)
        if n == 'moment': return np.hstack([A, v, i])
        if n == 'V': return v
        if n == 'VIcat': return np.hstack([v, i])
        if n == 'C': return np.hstack([A, v])
        raise ValueError(n)
    PP, PG, S = eval_mcmaster_gpu(featfn, ['moment', 'V', 'VIcat', 'C'])
    for r in S.to_dict('records'):
        all_rows.append({'key': key, **r})
    pm = PP[PP.model == 'moment'].sort_values('window_id')
    preds_moment[key] = pm.pred.to_numpy()

df = pd.DataFrame(all_rows)
df.to_csv(OUT_DIR / 'mcmaster_all_65dom.csv', index=False)
print(f'Done {len(files)} encoders in {time.time()-t0:.2f}s', flush=True)

# Summarize by condition and budget for 'moment' (AVIcat primary) and 'VIcat' (embedding-only V+I)
import re
def parse_key(k):
    m = re.match(r'(A1|A2)_lr([0-9e-]+)_s(\d)_N(\d+)', k)
    if m: return f'{m[1]} {m[2]}', int(m[3]), int(m[4])
    m = re.match(r'R_s(\d)', k)
    if m: return 'R', int(m[1]), 0
    return k, 0, 0

for mod in ('moment', 'VIcat', 'C', 'V'):
    sub = df[df.model == mod].copy()
    sub[['cond', 'tseed', 'N']] = sub.key.apply(lambda k: pd.Series(parse_key(k)))
    agg = sub.groupby(['cond', 'N'], as_index=False).agg(
        n_tseed=('tseed', 'count'),
        mae_mean=('cell_macro_mae', 'mean'),
        mae_sd=('cell_macro_mae', lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
        r2_mean=('cell_macro_r2', 'mean'),
        m1000_mean=('mae_m1000', 'mean'),
        m448N_mean=('mae_m448-N', 'mean'),
        m80_mean=('mae_m80', 'mean'),
    )
    agg.to_csv(OUT_DIR / f'mcmaster_summary_{mod}.csv', index=False)
    if mod in ('moment', 'VIcat'):
        print(f'\n=== McMaster {mod} summary ===')
        print(agg.round(4).to_string(index=False))
