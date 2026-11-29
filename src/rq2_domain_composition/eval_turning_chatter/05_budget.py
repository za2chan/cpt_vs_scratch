"""All 86 encoders: summary by family x budget, CPT-SCR paired per budget (same N and SCR 32k/64k vs CPT 16k),
corpus/budget pooled contrasts, distance-performance link. Fast vectorised macro-F1 for the experiment-cluster bootstrap."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import sys
METRIC = sys.argv[1] if len(sys.argv) > 1 else 'chunk_fw'   # chunk_fw (primary since 2026-11-17 amendment) | file | chunk
assert METRIC in ('chunk_fw', 'file', 'chunk')
TC = Path(__file__).resolve().parents[1]; R = TC / 'results'; OUT = R / f'budget_{METRIC}'; OUT.mkdir(exist_ok=True)
U = pd.read_csv(TC / 'data/units.csv'); files = U.file.unique(); fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
fy = U.groupby('file').y.first().reindex(files).to_numpy(); fexp = U.groupby('file').exp.first().reindex(files).to_numpy()
cnt = np.bincount(fidx)
CORP = ['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB']
# scoring units: file -> files (weight 1); chunk -> chunks (weight 1); chunk_fw -> chunks (weight 1/#chunks in file)
if METRIC == 'file': uy, uexp, uw = fy, fexp, np.ones(len(files))
else: uy, uexp, uw = U.y.to_numpy(), U.exp.to_numpy(), (1.0 / cnt[fidx] if METRIC == 'chunk_fw' else np.ones(len(U)))


def f1_counts(y, p, w):
    """macro-F1 for many weightings: w [B, n] file multiplicities -> [B]."""
    out = []
    for k in range(3):
        tp = (w * ((y == k) & (p == k))).sum(1); fp = (w * ((y != k) & (p == k))).sum(1); fn = (w * ((y == k) & (p != k))).sum(1)
        out.append(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0))
    return np.mean(out, 0)


def load(tag):
    P = np.load(R / 'oof' / f'{tag}.npz')['prob']
    if METRIC != 'file': return P
    return np.stack([np.add.at(z := np.zeros((len(files), 3)), fidx, p) or z / cnt[:, None] for p in P])


ex = np.unique(uexp); rng = np.random.default_rng(0)
BM = np.stack([np.bincount(np.searchsorted(ex, ex[rng.integers(0, len(ex), len(ex))]), minlength=len(ex)) for _ in range(2000)])
WB = BM[:, np.searchsorted(ex, uexp)].astype(float) * uw[None]   # [2000, units]
ONE = uw[None]

rows, FP = [], {}
for f in sorted((R / 'oof').glob('*.npz')):
    tag = f.stem
    if '__' not in tag: cond, key = tag, 'BASELINE'
    else: cond, key = tag.split('__')
    fp = load(tag); FP[tag] = fp
    reps = np.array([f1_counts(uy, q.argmax(1), ONE)[0] for q in fp])
    fam, n = (key.split('@N') + [None])[:2] if key != 'BASELINE' else (cond, None)
    corpus, arm = (fam.rsplit('_', 1) if '_' in fam and not fam.startswith('ZERO') else (fam, None))
    rows.append(dict(tag=tag, condition=cond, encoder=key, family=fam, corpus=corpus, arm=arm, N=int(n) if n else None,
                     f1_mean=reps.mean(), f1_sd=reps.std(ddof=1), reps=reps.round(4).tolist()))
S = pd.DataFrame(rows); S.to_csv(OUT / 'summary_all.csv', index=False)
rep = dict(zip(S.tag, S.reps.map(np.array)))


def paired(a, b):
    d = rep[a] - rep[b]
    pa, pb = FP[a].mean(0).argmax(1), FP[b].mean(0).argmax(1)
    bs = f1_counts(uy, pa, WB) - f1_counts(uy, pb, WB)
    return dict(diff=d.mean(), diff_sd=d.std(ddof=1), n_A_better=int((d > 0).sum()), boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5))


pr = []
for cond in ['emb', 'emb+amp']:
    for c in CORP:
        for N in [1000, 2000, 4000, 8000, 16000]:
            a, b = f'{cond}__{c}_CPT@N{N:06d}', f'{cond}__{c}_Scratch@N{N:06d}'
            pr.append(dict(cond=cond, corpus=c, comparison=f'CPT{N//1000}k-SCR{N//1000}k', N=N, **paired(a, b)))
        for N in [32000, 64000]:
            a, b = f'{cond}__{c}_CPT@N016000', f'{cond}__{c}_Scratch@N{N:06d}'
            pr.append(dict(cond=cond, corpus=c, comparison=f'CPT16k-SCR{N//1000}k', N=N, **paired(a, b)))
    for t in S[(S.condition == cond) & S.N.notna()].tag:
        pr.append(dict(cond=cond, corpus=t.split('__')[1], comparison='enc-ZERO_BASE', N=None, **paired(t, f'{cond}__ZERO_BASE@N000000')))
        pr.append(dict(cond=cond, corpus=t.split('__')[1], comparison='enc-fft', N=None, **paired(t, 'fft')))
P = pd.DataFrame(pr); P.to_csv(OUT / 'paired_all.csv', index=False)

# grids
E = S[(S.condition == 'emb') & S.arm.notna()]
grid = E.pivot_table(index=['corpus', 'arm'], columns='N', values='f1_mean').reindex(CORP, level=0)
grid.to_csv(OUT / 'grid_emb.csv')
zb = S[S.tag == 'emb__ZERO_BASE@N000000'].f1_mean.iloc[0]; zr = S[S.tag == 'emb__ZERO_RANDOM@N000000'].f1_mean.iloc[0]

# pooled contrasts: M-containing vs not, per arm x N (per-repeat)
Mset = ['M', 'RM', 'MB', 'RMB']; Nset = ['R', 'B', 'RB']
con = []
for arm in ['CPT', 'Scratch']:
    for N in sorted(E[E.arm == arm].N.unique()):
        e = E[(E.arm == arm) & (E.N == N)].set_index('corpus')
        d = np.mean([rep[e.loc[c, 'tag']] for c in Mset], 0) - np.mean([rep[e.loc[c, 'tag']] for c in Nset], 0)
        con.append(dict(arm=arm, N=int(N), M_minus_nonM=d.mean(), n_pos=int((d > 0).sum()),
                        minM=e.loc[Mset, 'f1_mean'].min(), maxNonM=e.loc[Nset, 'f1_mean'].max()))
C = pd.DataFrame(con); C.to_csv(OUT / 'M_contrast.csv', index=False)

# distance link (exploratory)
D = pd.read_csv(TC / 'distance/results/distance_summary.csv'); D = D[D.split == 'train_only']
lk = []
for v, m in [('B', 'D_W'), ('B', 'D_E'), ('B', 'D_W_noACF'), ('B', 'D_E_noACF'), ('C22', 'D_W'), ('C22', 'D_E')]:
    d = D[D.view == v].set_index('corpus')[m + '_mean']
    for arm in ['CPT', 'Scratch']:
        rh = []
        for N in sorted(E[E.arm == arm].N.unique()):
            e = E[(E.arm == arm) & (E.N == N)].set_index('corpus').f1_mean
            rh.append(spearmanr([d[c] for c in CORP], [e[c] for c in CORP]).statistic)
        # permutation over corpus labels, same permutation for all budgets
        import itertools
        perf = np.array([[E[(E.arm == arm) & (E.N == N)].set_index('corpus').f1_mean[c] for c in CORP] for N in sorted(E[E.arm == arm].N.unique())])
        dv = np.array([d[c] for c in CORP]); obs = np.mean(rh); null = []
        for pm in itertools.permutations(range(7)):
            null.append(np.mean([spearmanr(dv[list(pm)], p).statistic for p in perf]))
        null = np.array(null)
        lk.append(dict(view=v, metric=m, arm=arm, mean_rho=obs, rho_by_N=np.round(rh, 2).tolist(), p_perm_one_sided_neg=float((null <= obs + 1e-12).mean())))
LK = pd.DataFrame(lk); LK.to_csv(OUT / 'distance_link.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print('METRIC', METRIC); print('ZERO_BASE', round(zb, 3), 'ZERO_RANDOM', round(zr, 3), 'fft', round(S[S.tag == 'fft'].f1_mean.iloc[0], 3))
print(f'\n== {METRIC} macro-F1 (emb), mean over 10 repeats'); print(grid.round(3).to_string())
print('\n== CPT - SCR (emb)'); q = P[(P.cond == 'emb') & P.comparison.str.startswith('CPT')]
print(q.pivot(index='corpus', columns='comparison', values='diff').reindex(CORP).round(3).to_string())
print('\n   significant (boot CI excludes 0):'); print(q[(q.boot_lo > 0) | (q.boot_hi < 0)][['corpus', 'comparison', 'diff', 'n_A_better', 'boot_lo', 'boot_hi']].round(3).to_string(index=False))
print('\n   by comparison: #CPT better (of 7), mean diff'); print(q.groupby('comparison').agg(n_cpt_better=('diff', lambda x: int((x > 0).sum())), mean=('diff', 'mean')).round(3).to_string())
print('\n   emb+amp by comparison:'); q2 = P[(P.cond == 'emb+amp') & P.comparison.str.startswith('CPT')]
print(q2.groupby('comparison').agg(n_cpt_better=('diff', lambda x: int((x > 0).sum())), mean=('diff', 'mean')).round(3).to_string())
z = P[(P.cond == 'emb') & (P.comparison == 'enc-ZERO_BASE')]
print('\n== vs ZERO_BASE (emb): better', int((z['diff'] > 0).sum()), '/', len(z), '; CI>0:', int((z.boot_lo > 0).sum()), '; CI<0:', int((z.boot_hi < 0).sum()))
z = P[(P.cond == 'emb') & (P.comparison == 'enc-fft')]
print('== vs fft (emb): better', int((z['diff'] > 0).sum()), '/', len(z), '; CI>0:', int((z.boot_lo > 0).sum()), '; CI<0:', int((z.boot_hi < 0).sum()))
print('\n== M-containing minus R/B/RB (emb)'); print(C.round(3).to_string(index=False))
print('\n== distance link (negative = closer better)'); print(LK.round(3).to_string(index=False))
