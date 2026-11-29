"""Step 2: segments, windows, LOCO folds, validation records, current-change thresholds.
Segment break between samples k,k+1 when |Time[k+1]-Time[k]-1| > 0.1 s or any field is non-finite.
Within each segment [s,e): forecast origins t = s+512+512k (stride 512) with t+96 <= e.
Input = V[t-512:t], target96 = V[t:t+96], target30 = target96[:30]. Same origins for both horizons.
Validation (hyper-parameter selection only): per cell and temperature, 2 of the 10 drive-cycle records (rng seed 42),
whole records; the assignment is a property of the record and is reused in every fold where that cell is a training cell.
Outputs: data/windows.csv, data/X.npy (N,608) volts float64, data/I.npy (N,608) current A, data/folds.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; L, H, STRIDE, TOL = 512, 96, 512, 0.1
A = pd.read_csv(HERE/'audit'/'records_audit.csv')
rng = np.random.default_rng(42); val = set()
for (c, tc), g in A.sort_values('record_id').groupby(['cell_id', 'temp_C']):
    val |= set(rng.choice(g.record_id.to_numpy(), size=2, replace=False))
A['role_when_training_cell'] = np.where(A.record_id.isin(val), 'validation', 'fit')
rows, X, I, seginfo = [], [], [], []
for _, r in A.iterrows():
    z = np.load(HERE/'data'/'records'/f'{r.record_id}.npz'); t, v, i = z['time'], z['voltage'], z['current']
    fin = np.isfinite(t) & np.isfinite(v) & np.isfinite(i)
    brk = (np.abs(np.diff(t)-1) > TOL) | ~fin[:-1] | ~fin[1:]
    cuts = np.r_[0, np.nonzero(brk)[0]+1, len(t)]
    for sid, (s, e) in enumerate(zip(cuts[:-1], cuts[1:])):
        seginfo.append({'record_id': r.record_id, 'segment': sid, 'start': int(s), 'end': int(e), 'len': int(e-s),
                        'n_windows': max(0, (e-s-L-H)//STRIDE+1) if e-s >= L+H else 0})
        for o in range(s+L, e-H+1, STRIDE):
            assert np.all(np.abs(np.diff(t[o-L:o+H])-1) <= TOL)
            rows.append({'record_id': r.record_id, 'cell_id': r.cell_id, 'temp_C': r.temp_C, 'profile': r.profile,
                         'role_when_training_cell': r.role_when_training_cell, 'segment': sid, 'origin_idx': o,
                         'origin_time_s': t[o], 'last_input_time_s': t[o-1], 'soc_at_origin': z['soc'][o-1],
                         'batt_temp_input_mean': z['batt_temp'][o-L:o].mean()})
            X.append(v[o-L:o+H]); I.append(i[o-L:o+H])
W = pd.DataFrame(rows); W.insert(0, 'window_id', [f'{a}@{b}' for a, b in zip(W.record_id, W.origin_idx)])
W['time_note'] = 'origin_time_s = Arbin test-time counter (s) from the .mat Time field, relative (resets per test schedule); TimeStamp is a MATLAB datetime object not decoded'
X, I = np.stack(X), np.stack(I)
d = np.abs(I[:, L:] - I[:, L-1:L])  # |future current - last observed current|
W['dI_max_30'], W['dI_max_96'] = d[:, :30].max(1), d.max(1)
W.to_csv(HERE/'data'/'windows.csv', index=False); np.save(HERE/'data'/'X.npy', X); np.save(HERE/'data'/'I.npy', I)
pd.DataFrame(seginfo).to_csv(HERE/'audit'/'segments.csv', index=False)
A.to_csv(HERE/'audit'/'records_audit.csv', index=False)
cells = sorted(A.cell_id.unique()); folds = {}
for c in cells:
    tr = W.cell_id != c
    fold = {'test_cell': c, 'train_cells': [x for x in cells if x != c],
            'fit_idx': np.nonzero((tr & (W.role_when_training_cell == 'fit')).to_numpy())[0].tolist(),
            'val_idx': np.nonzero((tr & (W.role_when_training_cell == 'validation')).to_numpy())[0].tolist(),
            'test_idx': np.nonzero((~tr).to_numpy())[0].tolist()}
    trw = W[tr]
    fold['current_thresholds'] = {f'q{q}_{h}': float(np.quantile(trw[f'dI_max_{h}'], q/100)) for q in (75, 90) for h in (30, 96)}
    fold['current_threshold_rule'] = 'quantiles of dI_max_h = max_{k<h}|I[t+k]-I[t-1]| over all training-cell windows (fit+validation) of the fold'
    ptr, pte = set(W[tr].profile), set(W[~tr].profile)
    fold['profiles_shared_train_test'] = sorted(ptr & pte); fold['profiles_test_only'] = sorted(pte-ptr)
    fold['n'] = {k: len(fold[f'{k}_idx']) for k in ('fit', 'val', 'test')}
    fold['records'] = {'fit': int(W.iloc[fold['fit_idx']].record_id.nunique()), 'val': int(W.iloc[fold['val_idx']].record_id.nunique()),
                       'test': int(W.iloc[fold['test_idx']].record_id.nunique())}
    folds[c] = fold
json.dump(folds, open(HERE/'data'/'folds.json', 'w'))
print('windows', len(W), X.shape); print(W.groupby('cell_id').agg(records=('record_id', 'nunique'), windows=('window_id', 'size')).to_string())
print('records with 0 windows:', sorted(set(A.record_id) - set(W.record_id)))
for c, f in folds.items(): print(c, f['n'], f['records'], {k: round(v, 3) for k, v in f['current_thresholds'].items()}, 'shared profiles', len(f['profiles_shared_train_test']))
