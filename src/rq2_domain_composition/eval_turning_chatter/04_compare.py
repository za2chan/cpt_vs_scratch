"""Aggregate OOF predictions -> results/summary.csv, results/paired.csv (protocol metrics)."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score
TC = Path(__file__).resolve().parents[1]; R = TC / 'results'
U = pd.read_csv(TC / 'data/units.csv'); y = U.y.to_numpy()
files = U.file.unique(); fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
fy = U.groupby('file').y.first().reindex(files).to_numpy(); fexp = U.groupby('file').exp.first().reindex(files).to_numpy()
M = lambda a, b: f1_score(a, b, average='macro', labels=[0, 1, 2], zero_division=0)


def file_prob(P):
    out = np.zeros((len(files), 3)); np.add.at(out, fidx, P); return out / np.bincount(fidx)[:, None]


rows, PF = [], {}
for f in sorted((R / 'oof').glob('*.npz')):
    tag = f.stem; P = np.load(f)['prob']; assert P.shape == (10, len(U), 3) and np.allclose(P.sum(-1), 1)
    cond, key = (tag.split('__') + ['BASELINE'])[:2]; fp = np.stack([file_prob(p) for p in P]); PF[tag] = fp
    tj = json.load(open(f.with_suffix('.json')))
    m = dict(file_f1=[M(fy, q.argmax(1)) for q in fp], file_ba=[balanced_accuracy_score(fy, q.argmax(1)) for q in fp],
             chunk_f1=[M(y, p.argmax(1)) for p in P], chunk_ba=[balanced_accuracy_score(y, p.argmax(1)) for p in P])
    edge = np.mean([t[str(k)]['at_grid_edge'] if str(k) in t else t[k]['at_grid_edge'] for t in tj['tuning'] for k in range(5)])
    rows.append(dict(tag=tag, condition=cond, encoder=key, **{f'{k}_mean': np.mean(v) for k, v in m.items()},
                     **{f'{k}_sd': np.std(v, ddof=1) for k, v in m.items()}, C_at_grid_edge=edge, file_f1_reps=np.round(m['file_f1'], 4).tolist()))
S = pd.DataFrame(rows).sort_values(['condition', 'file_f1_mean'], ascending=[True, False]); S.to_csv(R / 'summary.csv', index=False)

# paired: per-repeat diff + experiment-cluster bootstrap on repeat-averaged file probs
rng = np.random.default_rng(0); ex = np.unique(fexp); fe = [np.flatnonzero(fexp == e) for e in ex]
BOOT = [np.concatenate([fe[i] for i in rng.integers(0, len(ex), len(ex))]) for _ in range(2000)]
rep = {t: np.array(r['file_f1_reps']) for t, r in S.set_index('tag').iterrows()}


def paired(a, b):
    d = rep[a] - rep[b]; pa, pb = PF[a].mean(0).argmax(1), PF[b].mean(0).argmax(1)
    bs = [M(fy[i], pa[i]) - M(fy[i], pb[i]) for i in BOOT]
    return dict(A=a, B=b, diff_mean=d.mean(), diff_sd=d.std(ddof=1), n_A_better=int((d > 0).sum()), n_tie=int((d == 0).sum()),
                avgprob_diff=M(fy, pa) - M(fy, pb), boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5))


pr = []
for cond in ['emb', 'emb+amp']:
    for c in ['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB']:
        a, b = f'{cond}__{c}_CPT@N016000', f'{cond}__{c}_Scratch@N016000'
        if a in rep and b in rep: pr.append(dict(kind='CPT-SCR', **paired(a, b)))
    for t in rep:
        if t.startswith(cond + '__') and 'ZERO_BASE' not in t and f'{cond}__ZERO_BASE@N000000' in rep:
            pr.append(dict(kind='enc-ZERO_BASE', **paired(t, f'{cond}__ZERO_BASE@N000000')))
        if t.startswith(cond + '__') and 'fft' in rep: pr.append(dict(kind='enc-fft', **paired(t, 'fft')))
P = pd.DataFrame(pr); P.to_csv(R / 'paired.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print(S.drop(columns='file_f1_reps').round(3).to_string(index=False)); print(); print(P.round(3).to_string(index=False))
