"""
Compute McMaster paired differences (CPT vs Scratch, vs A0, vs R, vs domain-specific encoders)
and cell-level / record-level bootstrap CIs.
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

PRJ = Path('/mnt/workspace/jaechan_lee/project')
FE = PRJ / 'final_encoder_evaluation'
OUT_DIR = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')

df_65 = pd.read_csv(OUT_DIR / 'mcmaster_all_65dom.csv')
df_rmb = pd.read_csv(FE / 'results/scr_ext/long.csv')
df_rmb_mcm = df_rmb[df_rmb.metric == 'mcmaster_MAE'].copy()

B = [2000, 4000, 8000, 16000, 32000, 64000]
BX = [76700, 96000, 128000]

def parse_key(k):
    m = re.match(r'(A1|A2)_lr([0-9e-]+)_s(\d)_N(\d+)', k)
    if m: return f'{m[1]} {m[2]}', int(m[3]), int(m[4])
    m = re.match(r'R_s(\d)', k)
    if m: return 'R', int(m[1]), 0
    return k, 0, 0

sub = df_65[df_65.model == 'moment'].copy()
sub[['cond', 'tseed', 'N']] = sub.key.apply(lambda k: pd.Series(parse_key(k)))

print('=== 1. 65-Domain CPT vs Scratch on McMaster (AVIcat, MAE %p, lower is better) ===')
a1 = sub[sub.cond == 'A1 1e-3'].set_index(['tseed', 'N'])
a2 = sub[sub.cond == 'A2 1e-3'].set_index(['tseed', 'N'])
a1b = sub[sub.cond == 'A1 1e-4'].set_index(['tseed', 'N'])
a0_mae = float(sub[sub.cond == 'A0'].cell_macro_mae.iloc[0])

rows_comp = []
for n in B:
    # 3 seeds
    d_1e3 = [a2.loc[(s, n), 'cell_macro_mae'] - a1.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)]  # + means A1 (CPT) has lower MAE (better)
    d_1e4 = [a2.loc[(s, n), 'cell_macro_mae'] - a1b.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)]
    c_m1000 = np.mean([a2.loc[(s, n), 'mae_m1000'] - a1.loc[(s, n), 'mae_m1000'] for s in (0, 1, 2)])
    c_m448 = np.mean([a2.loc[(s, n), 'mae_m448-N'] - a1.loc[(s, n), 'mae_m448-N'] for s in (0, 1, 2)])
    c_m80 = np.mean([a2.loc[(s, n), 'mae_m80'] - a1.loc[(s, n), 'mae_m80'] for s in (0, 1, 2)])
    rows_comp.append({
        'N': n,
        'A1_1e-3_mean': float(np.mean([a1.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)])),
        'A1_1e-3_sd': float(np.std([a1.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)], ddof=1)),
        'A1_1e-3_s0': float(a1.loc[(0, n), 'cell_macro_mae']),
        'A2_1e-3_mean': float(np.mean([a2.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)])),
        'A2_1e-3_sd': float(np.std([a2.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)], ddof=1)),
        'A2_1e-3_s0': float(a2.loc[(0, n), 'cell_macro_mae']),
        'A1_1e-4_mean': float(np.mean([a1b.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)])),
        'A1_1e-4_sd': float(np.std([a1b.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)], ddof=1)),
        'A1_1e-4_s0': float(a1b.loc[(0, n), 'cell_macro_mae']),
        'CPT_gain_1e-3 (A2-A1)': float(np.mean(d_1e3)),
        'CPT_gain_1e-3_sd': float(np.std(d_1e3, ddof=1)),
        'seed_wins_1e-3': int(sum(x > 0 for x in d_1e3)),
        'cell_gains_1e-3 (m1000/m448N/m80)': f'{c_m1000:+.3f} / {c_m448:+.3f} / {c_m80:+.3f}',
        'CPT_gain_1e-4 (A2-A1b)': float(np.mean(d_1e4)),
        'seed_wins_1e-4': int(sum(x > 0 for x in d_1e4)),
    })

df_c = pd.DataFrame(rows_comp)
df_c.to_csv(OUT_DIR / 'mcmaster_cpt_vs_scratch_65dom.csv', index=False)
print(df_c.round(4).to_string(index=False))

print('\n=== 2. Seed-0 Comparison: 65-Domain (Full Corpus) vs R/M/B Domain-Split Encoders on McMaster ===')
grid_mcm = pd.read_csv(FE / 'results/scr_ext/grid_mcmaster_MAE.csv', index_col=0)
# Add 65-domain seed 0 and 3-seed mean rows
s0_cpt = {f'C{n//1000}k': float(a1.loc[(0, n), 'cell_macro_mae']) for n in [2000, 4000, 8000, 16000]}
s0_scr = {f'S{n//1000}k': float(a2.loc[(0, n), 'cell_macro_mae']) for n in [2000, 4000, 8000, 16000, 32000, 64000]}
m3_cpt = {f'C{n//1000}k': float(np.mean([a1.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)])) for n in [2000, 4000, 8000, 16000]}
m3_scr = {f'S{n//1000}k': float(np.mean([a2.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)])) for n in [2000, 4000, 8000, 16000, 32000, 64000]}

grid_mcm.loc['65dom_s0_1e-3'] = pd.Series({**s0_cpt, **s0_scr})
grid_mcm.loc['65dom_3seed_1e-3'] = pd.Series({**m3_cpt, **m3_scr})
# Also add CPT 32k/64k for 65-domain
print(grid_mcm.round(3).to_string())
print('\n65-domain CPT at 32k / 64k (not available in R/M/B split):')
for n in [32000, 64000, 76700, 96000, 128000]:
    if (0, n) in a1.index:
        m3 = np.mean([a1.loc[(s, n), 'cell_macro_mae'] for s in (0, 1, 2)]) if (1, n) in a1.index else np.nan
        print(f'  N={n:6d}: CPT(1e-3) s0={a1.loc[(0, n), "cell_macro_mae"]:.3f} (3-seed={m3:.3f}) | CPT(1e-4) s0={a1b.loc[(0, n), "cell_macro_mae"]:.3f} | SCR(1e-3) s0={a2.loc[(0, n), "cell_macro_mae"]:.3f}')
