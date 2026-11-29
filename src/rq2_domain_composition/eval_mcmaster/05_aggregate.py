"""Step 5: metrics, checks, curves, current-change analysis, manifests. Usage: python -I 05_aggregate.py <raw_dir>"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
HERE = Path(__file__).resolve().parent; RAW = Path(sys.argv[1]); L = 512; RES = HERE/'results'
W = pd.read_csv(HERE/'data'/'windows.csv'); X = np.load(HERE/'data'/'X.npy'); folds = json.load(open(HERE/'data'/'folds.json'))
ENC = json.load(open(HERE/'encoders.json')); SEEDS = (42, 43, 44)
MODELS = ['persistence', 'ridge'] + [m for m in ENC if all((RES/'preds'/m/f'{c}_done.json').exists() for c in folds)] + ['diag_analog1nn']
CELLS = list(folds)

def preds(m, c, h):
    d = RES/'preds'/m
    if m in ('persistence', 'ridge', 'diag_analog1nn'): return [np.load(d/f'{c}_H{h}.npy')]
    return [np.load(d/f'{c}_H{h}_seed{s}.npy') for s in SEEDS]

# ---- checks: identical test window ids across models
checks = {}
for c, f in folds.items():
    ref = np.array(f['test_idx'])
    checks[f'test_idx_identical_{c}'] = all(np.array_equal(np.load(RES/'preds'/m/f'{c}_idx.npy'), ref) for m in MODELS)
# ---- raw record cross-check (re-read the .mat directly)
w = W[W.record_id == 'm80_+25C_REORDERED1'].iloc[3]; k = int(w.name)
A = pd.read_csv(HERE/'audit'/'records_audit.csv'); path = A.set_index('record_id').loc[w.record_id, 'path']
s = sio.loadmat(RAW/path, squeeze_me=True, struct_as_record=False)['meas']; o = int(w.origin_idx)
pp = np.load(RES/'preds'/'persistence'/f'm80_H96.npy')[list(folds['m80']['test_idx']).index(k)]
checks['raw_crosscheck'] = {'window_id': w.window_id, 'raw_file': path, 'raw_Time_last_input_s': float(s.Time[o-1]),
    'raw_Time_first_target_s': float(s.Time[o]), 'gap_s': float(s.Time[o]-s.Time[o-1]),
    'gap_within_window_min_max_s': [float(np.diff(s.Time[o-L:o+96]).min()), float(np.diff(s.Time[o-L:o+96]).max())],
    'input_equals_raw_voltage': bool(np.array_equal(X[k, :L], s.Voltage[o-L:o])), 'target_equals_raw_voltage': bool(np.array_equal(X[k, L:], s.Voltage[o:o+96])),
    'persistence_repeats_last_input': bool(np.all(pp == s.Voltage[o-1])), 'raw_last_input_V': float(s.Voltage[o-1]), 'raw_first_target_V': float(s.Voltage[o]),
    'unit_check': f'Voltage field in V (range {A.v_min.min():.3f}-{A.v_max.max():.3f}); |err| in V x 1000 = mV; e.g. |{s.Voltage[o]:.6f}-{s.Voltage[o-1]:.6f}| V = {abs(s.Voltage[o]-s.Voltage[o-1])*1e3:.3f} mV'}
(RES/'checks.json').write_text(json.dumps(checks, indent=1)); print(json.dumps(checks, indent=1))

# ---- per-cell metrics
rows, curves, curr = [], [], []
for h in (30, 96):
    for c, f in folds.items():
        ti = np.array(f['test_idx']); Y = X[ti, L:L+h]; Wt = W.iloc[ti]
        pe = np.abs(preds('persistence', c, h)[0]-Y)*1e3; pmae = pe.mean()
        thr = {q: f['current_thresholds'][f'q{q}_{h}'] for q in (75, 90)}
        for m in MODELS:
            P = preds(m, c, h); E = [np.abs(p-Y)*1e3 for p in P]; maes = [e.mean() for e in E]
            rows.append({'horizon_s': h, 'test_cell': c, 'model': m, 'n_records': Wt.record_id.nunique(), 'n_windows': len(ti),
                         'mae_mV': np.mean(maes), 'mae_mV_seed_sd': np.std(maes, ddof=1) if len(maes) > 1 else 0., 'n_head_seeds': len(maes),
                         'rmse_mV': np.mean([np.sqrt((e**2).mean()) for e in E]), 'persistence_mae_mV': pmae, 'improvement_vs_persistence_mV': pmae-np.mean(maes),
                         'mae_seed_values': ';'.join(f'{x:.4f}' for x in maes)})
            if h == 96:
                for st, v in enumerate(np.mean([e.mean(0) for e in E], 0)): curves.append({'test_cell': c, 'model': m, 'step_s': st+1, 'mae_mV': v})
            for q, t in thr.items():
                hi = (Wt[f'dI_max_{h}'] >= t).to_numpy()
                for nm, msk in (('high', hi), ('rest', ~hi)):
                    mm = np.mean([e[msk].mean() for e in E])
                    curr.append({'horizon_s': h, 'test_cell': c, 'model': m, 'threshold': f'q{q}', 'threshold_A': t, 'bin': nm, 'n_windows': int(msk.sum()),
                                 'mae_mV': mm, 'persistence_mae_mV': pe[msk].mean(), 'improvement_vs_persistence_mV': pe[msk].mean()-mm})
        # schedule-match bins: does a training-cell window with the same (profile, temp, origin_idx) exist?
        tr = W.iloc[f['fit_idx']+f['val_idx']]; key = set(zip(tr.profile, tr.temp_C, tr.origin_idx))
        match = np.array([k in key for k in zip(Wt.profile, Wt.temp_C, Wt.origin_idx)])
        for m in MODELS:
            E = [np.abs(p-Y)*1e3 for p in preds(m, c, h)]
            for nm, msk in (('same_schedule_in_train', match), ('no_match', ~match)):
                if msk.sum() == 0: continue
                mm = np.mean([e[msk].mean() for e in E])
                curr.append({'horizon_s': h, 'test_cell': c, 'model': m, 'threshold': 'schedule_match', 'threshold_A': np.nan, 'bin': nm,
                             'n_windows': int(msk.sum()), 'mae_mV': mm, 'persistence_mae_mV': pe[msk].mean(), 'improvement_vs_persistence_mV': pe[msk].mean()-mm})
R = pd.DataFrame(rows); R.to_csv(RES/'per_cell_results.csv', index=False)
C = pd.DataFrame(curves); C.to_csv(RES/'horizon_curve_H96_per_cell.csv', index=False)
Cm = C.groupby(['model', 'step_s']).mae_mV.mean().unstack(0); Cm.to_csv(RES/'horizon_curve_H96_cellmean.csv')
CU = pd.DataFrame(curr); CU.to_csv(RES/'current_change_bins.csv', index=False)
S = R.groupby(['horizon_s', 'model'], sort=False).agg(mae_mV_cellmean=('mae_mV', 'mean'), persistence_mae_mV_cellmean=('persistence_mae_mV', 'mean'),
        improvement_mV_cellmean=('improvement_vs_persistence_mV', 'mean'), n_cells_improved=('improvement_vs_persistence_mV', lambda s: int((s > 0).sum())),
        n_windows=('n_windows', 'sum')).reset_index()
for h in (30, 96):
    sub = R[R.horizon_s == h]
    for c in CELLS:
        r = sub[sub.test_cell == c].set_index('model').mae_mV
        S.loc[S.horizon_s == h, f'mae_{c}'] = S.loc[S.horizon_s == h, 'model'].map(r).values
        S.loc[S.horizon_s == h, f'rank_{c}'] = S.loc[S.horizon_s == h, 'model'].map(r.rank()).values
S.to_csv(RES/'summary_by_horizon.csv', index=False); print(S.round(3).to_string())
CUs = CU.groupby(['horizon_s', 'threshold', 'bin', 'model'], sort=False).agg(mae_mV_cellmean=('mae_mV', 'mean'), improvement_mV_cellmean=('improvement_vs_persistence_mV', 'mean'),
        n_cells_improved=('improvement_vs_persistence_mV', lambda s: int((s > 0).sum())), n_windows=('n_windows', 'sum')).reset_index()
CUs.to_csv(RES/'current_change_summary.csv', index=False); print(CUs[CUs.threshold == 'q75'].round(3).to_string())

# ---- per-window predictions for later comparison
for h in (30, 96):
    out = {'window_id': [], 'y_V': []}; pm = {m: [] for m in MODELS}; ps = {}
    for c, f in folds.items():
        ti = np.array(f['test_idx']); out['window_id'] += W.window_id.iloc[ti].tolist(); out['y_V'].append(X[ti, L:L+h])
        for m in MODELS:
            P = preds(m, c, h); pm[m].append(np.mean(P, 0))
            if len(P) > 1:
                for s, p in zip(SEEDS, P): ps.setdefault(f'{m}__seed{s}', []).append(p)
    np.savez_compressed(RES/f'test_predictions_H{h}.npz', window_id=np.array(out['window_id']), y_V=np.concatenate(out['y_V']),
                        **{f'pred_V__{m}': np.concatenate(v) for m, v in pm.items()}, **{f'pred_V__{k}': np.concatenate(v) for k, v in ps.items()})
    E = pd.DataFrame({'window_id': out['window_id']}).merge(W[['window_id', 'record_id', 'cell_id', 'temp_C', 'profile', 'origin_idx', 'origin_time_s', f'dI_max_{h}']], on='window_id')
    Y = np.concatenate(out['y_V'])
    for m in MODELS: E[f'mae_mV__{m}'] = np.abs(np.concatenate(pm[m]) - Y).mean(1)*1e3 if m in ('persistence', 'ridge', 'diag_analog1nn') else np.mean([np.abs(np.concatenate(ps[f'{m}__seed{s}'])-Y).mean(1) for s in SEEDS], 0)*1e3
    E.to_csv(RES/f'per_window_mae_H{h}.csv', index=False)

# ---- curve figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
fig, axs = plt.subplots(1, 4, figsize=(17, 4), sharey=False)
for ax, (title, df) in zip(axs, [('3-cell mean', Cm)] + [(c, C[C.test_cell == c].pivot(index='step_s', columns='model', values='mae_mV')) for c in CELLS]):
    for i, m in enumerate(MODELS): ax.plot(df.index, df[m], color=COL[i], lw=2, label=m)
    ax.set_title(f'{title}' if title == '3-cell mean' else f'test cell {title}'); ax.set_xlabel('forecast step (s)'); ax.grid(alpha=.25, lw=.5)
    for s in ax.spines.values(): s.set_alpha(.3)
axs[0].set_ylabel('MAE (mV)'); axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(RES/'horizon_curve_H96.png', dpi=130)

# ---- manifests
W.to_csv(RES/'window_manifest.csv', index=False)
fm = []
for c, f in folds.items():
    for part in ('fit', 'val', 'test'):
        sub = W.iloc[f[f'{part}_idx']]
        for r, g in sub.groupby('record_id'): fm.append({'test_cell': c, 'part': part, 'record_id': r, 'cell_id': g.cell_id.iloc[0], 'temp_C': g.temp_C.iloc[0], 'profile': g.profile.iloc[0], 'n_windows': len(g)})
pd.DataFrame(fm).to_csv(RES/'split_manifest.csv', index=False)
json.dump({c: {k: f[k] for k in ('test_cell', 'train_cells', 'n', 'records', 'current_thresholds', 'current_threshold_rule', 'profiles_shared_train_test', 'profiles_test_only')} for c, f in folds.items()},
          open(RES/'fold_summary.json', 'w'), indent=1)
ck = []
for m, e in ENC.items():
    r = {'label': m, **e, 'evaluated': m in MODELS}
    if e['checkpoint'] != 'vanilla':
        import torch; z = torch.load(e['checkpoint'], map_location='cpu', weights_only=False); a = z['args']
        r.update({'sha256': hashlib.sha256(open(e['checkpoint'], 'rb').read()).hexdigest(), 'pretrain_seed': a['seed'], 'pretrain_epochs': a['epochs'],
                  'pretrain_batch_size': a['batch_size'], 'pretrain_lr': a['lr'], 'optimizer_steps_logged': len(z['metrics']['step_train_losses']),
                  'data_source': a['data_source'], 'extra_dirs': '|'.join(a.get('extra_awesome_dirs', [])),
                  'corpus_record': '/mnt/workspace/jaechan_lee/project/final_retrain_v3/expected_corpus.json (65 contributing domains)'})
    ck.append(r)
pd.DataFrame(ck).to_csv(RES/'checkpoints.csv', index=False)
print('models', MODELS)
