"""Build chunk windows, metadata, baseline features and the 10 repeated outer fold assignments (config/protocol.json)."""
import glob, hashlib, json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedGroupKFold

TC = Path(__file__).resolve().parents[1]; P = json.load(open(TC / 'config/protocol.json'))
D = P['data']['root']; LAB = P['data']['classes']; L, K = 512, 8
rows, W = [], []
for f in sorted(glob.glob(os.path.join(D, '*.parquet'))):
    b = os.path.basename(f)[:-8]; p = b.split('_')
    if p[0] not in LAB: continue
    df = pd.read_parquet(f); x = df.acceleration_x.to_numpy(np.float32); so = df.stickout.unique(); assert len(so) == 1
    exp = f'{so[0]}|{int(p[1])}|{p[2]}'
    nc = len(x) // (L * K); assert nc >= 1, b
    for c in range(nc):
        seg = x[c * L * K:(c + 1) * L * K]; W.append(seg.reshape(K, L))
        rows.append(dict(chunk=len(rows), file=b, cls=p[0], y=LAB[p[0]], exp=exp, stickout=so[0], rpm=int(p[1]), doc=p[2], c=c))
U = pd.DataFrame(rows); W = np.stack(W)  # [N,8,512]
print('chunks', len(U), 'files', U.file.nunique(), 'experiments', U.exp.nunique(), U.cls.value_counts().to_dict())

# baseline features
edges = np.unique(np.round(np.geomspace(1, 257, 17)).astype(int)); hann = np.hanning(L)
xc = W - W.mean(-1, keepdims=True); Pw = np.abs(np.fft.rfft(xc * hann, axis=-1)) ** 2
bp = np.stack([Pw[..., a:b].sum(-1) for a, b in zip(edges[:-1], edges[1:])], -1).mean(1)
flat = W.reshape(len(W), -1).astype(np.float64); sd = flat.std(1); logsd = np.log(sd + 1e-12)
fft = np.column_stack([logsd, np.log(bp / bp.sum(1, keepdims=True) + 1e-12)])
rms = np.sqrt((flat ** 2).mean(1)); am = np.abs(flat).mean(1); pk = np.abs(flat).max(1)
stats = np.column_stack([flat.mean(1), logsd, np.log(rms), skew(flat, axis=1), kurtosis(flat, axis=1), np.log(np.ptp(flat, 1)),
                         np.log(pk / rms), np.log(am), np.log(rms / am), np.log(pk / am)])
assert np.isfinite(fft).all() and np.isfinite(stats).all()

# repeated outer folds
y, g = U.y.to_numpy(), U.exp.to_numpy(); folds = {}
for r in range(10):
    for s in range(1000 * r, 1000 * r + 100):
        f = np.full(len(U), -1)
        for i, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y, g)): f[te] = i
        if all(len(set(y[f == i])) == 3 for i in range(5)): break
    else: raise RuntimeError(r)
    folds[f'r{r}'] = f; U[f'fold_r{r}'] = f; print(f'repeat {r}: seed {s}, test chunks/fold', np.bincount(f).tolist())
    assert all(len(set(g[f == i]) & set(g[f != i])) == 0 for i in range(5))
out = TC / 'data'; U.to_csv(out / 'units.csv', index=False)
np.save(out / 'windows.npy', W); np.savez(out / 'baselines.npz', amp=logsd[:, None], fft=fft, stats=stats)
sha = hashlib.sha256(W.tobytes()).hexdigest()
json.dump(dict(windows_sha256=sha, units_sha256=hashlib.sha256(open(out / 'units.csv', 'rb').read()).hexdigest(), n_chunks=len(U),
               shape=list(W.shape)), open(out / 'task.json', 'w'), indent=1)
print('windows sha', sha)
