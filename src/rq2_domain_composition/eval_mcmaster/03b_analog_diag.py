"""Diagnostic (not one of the planned models): 1-nearest-neighbour analog forecast.
For each test window, find the training-cell window (fit+validation, other cells only) whose 512-point input is closest
after per-window z-normalisation (stats of the 512 past points only), and copy its normalised future, re-scaled with the
test window's own past mean/std. No hyper-parameters. Also records whether the neighbour is the same profile/origin.
Purpose: measure how much of the unseen-cell task is solvable by replaying the same drive schedule from another cell."""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; L = 512
X = np.load(HERE/'data'/'X.npy'); W = pd.read_csv(HERE/'data'/'windows.csv'); folds = json.load(open(HERE/'data'/'folds.json'))
x = X[:, :L]; m = x.mean(1, keepdims=True); s = x.std(1, keepdims=True)+1e-3; Z = (x-m)/s
d = HERE/'results'/'preds'/'diag_analog1nn'; d.mkdir(parents=True, exist_ok=True); info = {}
for c, f in folds.items():
    tr = np.array(f['fit_idx']+f['val_idx']); ti = np.array(f['test_idx'])
    D = (Z[ti]**2).sum(1)[:, None] + (Z[tr]**2).sum(1)[None] - 2*Z[ti]@Z[tr].T; nn = tr[D.argmin(1)]
    for h in (30, 96): np.save(d/f'{c}_H{h}.npy', (X[nn, L:L+h]-m[nn])/s[nn]*s[ti]+m[ti])
    np.save(d/f'{c}_idx.npy', ti)
    info[c] = {'nn_same_profile': float((W.profile.values[nn] == W.profile.values[ti]).mean()),
               'nn_same_profile_and_origin_idx': float(((W.profile.values[nn] == W.profile.values[ti]) & (W.origin_idx.values[nn] == W.origin_idx.values[ti])).mean()),
               'nn_same_temp': float((W.temp_C.values[nn] == W.temp_C.values[ti]).mean()),
               'test_windows_with_same_profile_temp_origin_in_train': float(pd.Series(list(zip(W.profile.values[ti], W.temp_C.values[ti], W.origin_idx.values[ti]))).isin(set(zip(W.profile.values[tr], W.temp_C.values[tr], W.origin_idx.values[tr]))).mean())}
    pd.DataFrame({'test_window_id': W.window_id.values[ti], 'nn_window_id': W.window_id.values[nn]}).to_csv(d/f'{c}_neighbours.csv', index=False)
json.dump(info, open(d/'neighbour_stats.json', 'w'), indent=1); print(json.dumps(info, indent=1))
