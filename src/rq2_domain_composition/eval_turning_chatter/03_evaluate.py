"""Usage: python 03_evaluate.py KEY [KEY ...]   (KEY = encoder key or BASE:amp / BASE:fft / BASE:stats)
Encoder keys are evaluated in two conditions: emb, emb+amp. Writes results/oof/<cond>__<KEY>.npz (prob [10,N,3]) + .json (tuning)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
TC = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/mnt/workspace/jaechan_lee/project/downstream_pilots')
from common_eval import nested_cv  # noqa

U = pd.read_csv(TC / 'data/units.csv'); y = U.y.to_numpy(); g = U.exp.to_numpy(); B = np.load(TC / 'data/baselines.npz')
OUT = TC / 'results/oof'; OUT.mkdir(parents=True, exist_ok=True)
for key in sys.argv[1:]:
    if key.startswith('BASE:'):
        feats = {key[5:]: B[key[5:]]}
    else:
        E = np.load(TC / 'emb_cache' / f'{key}.npz')['emb']; assert E.shape[0] == len(U)
        feats = {'emb': E, 'emb+amp': np.column_stack([E, B['amp']])}
    t0 = time.time(); probs = {n: [] for n in feats}; tune = {n: [] for n in feats}
    for r in range(10):
        fo = U[f'fold_r{r}'].to_numpy(); outer = dict(zip(g, fo))
        assert all(len(set(fo[g == e])) == 1 for e in np.unique(g))
        pred, prob, sel, _ = nested_cv(feats, y, g, outer, k_inner=4, inner_seed=42, n_jobs=16)
        for n in feats:
            probs[n].append(prob[n]); tune[n].append({f: {k: v for k, v in sel[(n, f)].items() if k != 'inner_curve'} for f in range(5)})
    for n in feats:
        tag = n if key.startswith('BASE:') else f'{n}__{key}'
        np.savez(OUT / f'{tag}.npz', prob=np.stack(probs[n]))
        json.dump(dict(key=key, condition=n, tuning=tune[n], seconds=time.time() - t0), open(OUT / f'{tag}.json', 'w'), indent=1, default=str)
    print(key, f'{time.time() - t0:.0f}s', flush=True)
