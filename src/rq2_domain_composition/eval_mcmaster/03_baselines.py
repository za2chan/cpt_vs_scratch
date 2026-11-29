"""Step 3: persistence + multi-output ridge, LOCO 3 folds x H in {30, 96}.
Ridge: y_hat = x_last + b + W (x[:-1] - x_last)  (linear in the 512 past voltages; alpha -> inf gives persistence + mean offset).
Fit on the fold's 'fit' windows, alpha chosen by validation MSE (same selection metric as the MOMENT head protocol)
from ALPHAS; no test data used. Predictions saved in volts: results/preds/<model>/<testcell>_H<h>.npy (+ test idx)."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; L = 512
X = np.load(HERE/'data'/'X.npy'); folds = json.load(open(HERE/'data'/'folds.json'))
ALPHAS = [10.0**k for k in np.arange(-6, 3.01, 0.5)]
def save(model, c, h, pred, idx, extra=None):
    d = HERE/'results'/'preds'/model; d.mkdir(parents=True, exist_ok=True)
    np.save(d/f'{c}_H{h}.npy', pred.astype(np.float64)); np.save(d/f'{c}_idx.npy', np.asarray(idx))
    if extra: json.dump(extra, open(d/f'{c}_H{h}.json', 'w'), indent=1)
for c, f in folds.items():
    fi, vi, ti = (np.array(f[k]) for k in ('fit_idx', 'val_idx', 'test_idx'))
    for h in (30, 96):
        Y = X[:, L:L+h]; last = X[:, L-1:L]
        save('persistence', c, h, np.repeat(last[ti], h, 1), ti)
        Z = X[:, :L-1] - last; R = Y - last
        zm, rm = Z[fi].mean(0), R[fi].mean(0); Zc, Rc = Z[fi]-zm, R[fi]-rm
        U, s, Vt = np.linalg.svd(Zc, full_matrices=False); UR = U.T @ Rc
        trials = []
        for a in ALPHAS:
            Wt = Vt.T @ ((s/(s**2+a))[:, None]*UR)
            pv = last[vi] + rm + (Z[vi]-zm) @ Wt
            trials.append({'alpha': a, 'val_mse_V2': float(np.mean((pv-Y[vi])**2)), 'val_mae_mV': float(np.mean(np.abs(pv-Y[vi]))*1e3)})
        best = min(trials, key=lambda r: (r['val_mse_V2'], -r['alpha']))  # ties -> larger alpha
        a = best['alpha']; Wt = Vt.T @ ((s/(s**2+a))[:, None]*UR)
        pt = last[ti] + rm + (Z[ti]-zm) @ Wt
        save('ridge', c, h, pt, ti, {'selected_alpha': a, 'selected_at_grid_edge': a in (ALPHAS[0], ALPHAS[-1]),
                                    'selection': 'min validation MSE', 'trials': trials,
                                    'n_fit': len(fi), 'n_val': len(vi)})
        print(c, h, 'alpha', a, 'val MAE mV', round(best['val_mae_mV'], 3), 'test MAE mV ridge',
              round(np.mean(np.abs(pt-Y[ti]))*1e3, 3), 'persist', round(np.mean(np.abs(last[ti]-Y[ti]))*1e3, 3), flush=True)
