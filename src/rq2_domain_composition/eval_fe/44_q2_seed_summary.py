"""Q2 (M, B, MB) seed summary, 2026-11-21: Turning Chatter chunk_fw macro-F1 (emb, mean of 10 CV repeats; primary since
2026-11-17 amendment) and McMaster cell_macro_mae, for {M,B,MB} x {CPT,Scratch} x N=1k..64k x seeds 0/1/2.
Seed 0 keys = existing families (M_CPT@N..., M_Scratch@N...; CPT 32k/64k from the q2 manifest, Scratch 32k/64k from scr_ext);
seeds 1/2 = {c}_{arm}_s{seed}@N... . Writes results/q2_gapfill_seeds/{per_seed,summary,gap}.csv and summary.md."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
PRJ = Path('/mnt/workspace/jaechan_lee/project'); TC = PRJ / 'turning_chatter_eval'; FE = PRJ / 'final_encoder_evaluation'
PE = FE / 'results/final_encoder_evaluation/per_encoder'; OUT = FE / 'results/q2_gapfill_seeds'; OUT.mkdir(parents=True, exist_ok=True)
U = pd.read_csv(TC / 'data/units.csv'); files = U.file.unique(); fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
uy = U.y.to_numpy(); uw = 1.0 / np.bincount(fidx)[fidx]   # chunk_fw


def f1(y, p, w):
    out = []
    for k in range(3):
        tp = (w * ((y == k) & (p == k))).sum(); fp = (w * ((y != k) & (p == k))).sum(); fn = (w * ((y == k) & (p != k))).sum()
        out.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0)
    return float(np.mean(out))


def tc(key):
    f = TC / 'results/oof' / f'emb__{key}.npz'
    if not f.exists(): return np.nan
    return float(np.mean([f1(uy, q.argmax(1), uw) for q in np.load(f)['prob']]))


def mc(key):
    f = PE / key / 'mcmaster/summary.csv'
    if not f.exists(): return np.nan
    s = pd.read_csv(f); s = s[s.model == 'moment'] if 'model' in s else s
    return float(s.cell_macro_mae.iloc[0])


NS = [1000, 2000, 4000, 8000, 16000, 32000, 64000]
rows = []
for c in ['M', 'B', 'MB']:
    for arm in ['CPT', 'Scratch']:
        for n in NS:
            for s in (0, 1, 2):
                key = f'{c}_{arm}@N{n:06d}' if s == 0 else f'{c}_{arm}_s{s}@N{n:06d}'
                rows.append(dict(corpus=c, arm=arm, N=n, seed=s, key=key, tc_f1=tc(key), mc_mae=mc(key)))
D = pd.DataFrame(rows); D.to_csv(OUT / 'per_seed.csv', index=False)
miss = D[D[['tc_f1', 'mc_mae']].isna().any(axis=1)]
print('missing results:', len(miss), miss.key.tolist()[:10])

g = D.groupby(['corpus', 'arm', 'N'])
S = g.agg(tc_mean=('tc_f1', 'mean'), tc_sd=('tc_f1', 'std'), mc_mean=('mc_mae', 'mean'), mc_sd=('mc_mae', 'std'),
          n_tc=('tc_f1', 'count'), n_mc=('mc_mae', 'count')).reset_index()
S.to_csv(OUT / 'summary.csv', index=False)

W = D.pivot_table(index=['corpus', 'N', 'seed'], columns='arm', values=['tc_f1', 'mc_mae'])
W.columns = [f'{a}_{b}' for a, b in W.columns]; W = W.reset_index()
W['tc_gap'] = W['tc_f1_CPT'] - W['tc_f1_Scratch']          # >0 = CPT better
W['mc_adv'] = W['mc_mae_Scratch'] - W['mc_mae_CPT']        # >0 = CPT better
G = W.groupby(['corpus', 'N']).agg(tc_gap_mean=('tc_gap', 'mean'), tc_gap_sd=('tc_gap', 'std'),
                                    tc_cpt_wins=('tc_gap', lambda x: int((x > 0).sum())),
                                    mc_adv_mean=('mc_adv', 'mean'), mc_adv_sd=('mc_adv', 'std'),
                                    mc_cpt_wins=('mc_adv', lambda x: int((x > 0).sum())), n=('tc_gap', 'count')).reset_index()
G.to_csv(OUT / 'gap.csv', index=False)

zb, zr = 'ZERO_BASE@N000000', 'ZERO_RANDOM@N000000'
md = [f'# Q2 seed summary (seeds 0/1/2, mean ± SD across seeds)\n',
      f'Baselines: ZERO_BASE TC {tc(zb):.4f} / MC {mc(zb):.4f}; ZERO_RANDOM TC {tc(zr):.4f} / MC {mc(zr):.4f}\n',
      '| Corpus | Arm | N | TC chunk_fw F1 ↑ | McMaster MAE ↓ |', '|---|---|---:|---:|---:|']
for r in S.itertuples():
    md.append(f'| {r.corpus} | {r.arm} | {r.N // 1000}k | {r.tc_mean:.4f} ± {r.tc_sd:.4f} | {r.mc_mean:.4f} ± {r.mc_sd:.4f} |')
md += ['', '| Corpus | N | TC gap CPT−Scr | CPT wins | MC adv Scr−CPT | CPT wins |', '|---|---:|---:|---:|---:|---:|']
for r in G.itertuples():
    md.append(f'| {r.corpus} | {r.N // 1000}k | {r.tc_gap_mean:+.4f} ± {r.tc_gap_sd:.4f} | {r.tc_cpt_wins}/{r.n} | {r.mc_adv_mean:+.4f} ± {r.mc_adv_sd:.4f} | {r.mc_cpt_wins}/{r.n} |')
(OUT / 'summary.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
