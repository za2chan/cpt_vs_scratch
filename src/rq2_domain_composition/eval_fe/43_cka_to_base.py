"""2026-11-17 representation drift from the public model: linear CKA between each checkpoint's frozen embeddings and
ZERO_BASE (public MOMENT-1-small) on the same downstream windows (embedding_cache/<task>/<key>.npz, never re-embedded).
Arrays: paderborn 'emb' [2159 units, 512]; cnc 'emb' [967, 8, 512] flattened to rows; mcmaster 'v_m1000' [7022, 512]. Up to 20,000 rows (fixed seed subsample) per task. CKA computed in float64 on centered features.
Writes results/lr_probe/cka_to_base.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
OUT = FE / 'results/lr_probe'; OUT.mkdir(parents=True, exist_ok=True)
MAXN = 20000


def pick(z, task):
    if task == 'mcmaster': return 'v_m1000'
    return 'emb'   # paderborn [units, 512]; cnc [units, 8, 512] -> reshaped to [units*8, 512]


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    xy = np.linalg.norm(X.T @ Y, 'fro') ** 2
    return xy / (np.linalg.norm(X.T @ X, 'fro') * np.linalg.norm(Y.T @ Y, 'fro'))


rows = []
for task in ('paderborn', 'mcmaster', 'cnc'):
    d = CACHE / task
    zb = np.load(d / 'ZERO_BASE@N000000.npz'); key = pick(zb, task)
    flat = lambda a: a.reshape(-1, a.shape[-1])
    n = len(flat(zb[key])); idx = np.sort(np.random.default_rng(0).choice(n, min(n, MAXN), replace=False))
    B = flat(zb[key])[idx].astype(np.float64)
    print(task, key, n, flush=True)
    for f in sorted(d.glob('*.npz')):
        k = f.stem
        if k.startswith('PILOT') or '@' not in k: continue
        z = np.load(f)
        if key not in z.files or z[key].shape != zb[key].shape: continue
        rows.append(dict(task=task, array=key, key=k, cka_to_base=cka(flat(z[key])[idx].astype(np.float64), B)))
df = pd.DataFrame(rows)
df['family'] = df.key.str.split('@').str[0]; df['N'] = df.key.str.split('@').str[1].str[1:].astype(int)
df.to_csv(OUT / 'cka_to_base.csv', index=False)
print(df.pivot_table(index='family', columns=['task', 'N'], values='cka_to_base').round(3).to_string())
