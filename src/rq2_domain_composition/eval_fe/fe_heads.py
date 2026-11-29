"""Heads / metrics for the three tasks (protocol sections 3-5). Pure functions of (features, task units); no encoder code.
Paderborn: StandardScaler + L2 LogisticRegression(lbfgs), C in 10^[-4:0.5:3], inner StratifiedGroupKFold(4, seed 42) over
           training bearings by mean inner balanced accuracy (ties -> smaller C), refit on all training bearings
           (= downstream_pilots/common_eval.nested_cv, reused as is).
CNC:       StandardScaler + Ridge, alpha in 10^[-1:0.5:7], inner GroupKFold(4) over training tools by tool-macro MAE
           (ties -> larger alpha), refit on all training tools, predictions clipped to [0,1] (= followup_rul/01).
           cycle+moment_w: per-block scalers, MOMENT block x w, w in {0,.1,.2,.5,1}, (w, alpha) jointly by inner CV
           (ties -> smaller w, then larger alpha) (= followup_rul/02 with block fixed to 'mean').
McMaster:  StandardScaler(fit windows) + ridge closed form (SVD, intercept), alpha in 10^[-3:0.5:5], min val MAE on the
           record-level val windows (ties -> larger alpha), fit on fit windows only, no clipping (= soc4_pilot/04_regress)."""
import sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, mean_squared_error
sys.path.insert(0, '/mnt/workspace/jaechan_lee/project/downstream_pilots'); import common_eval as CE  # noqa: E402
NJ = 16   # container CPU quota
PB_CL = ['healthy', 'inner', 'outer']


# ---------------- Paderborn ----------------
def paderborn(feats, U):
    """feats: {name: [N,D]} in units.csv order. Returns predictions DataFrame, per-fold, per-bearing, summary, tuning."""
    y = U.label.map({c: i for i, c in enumerate(PB_CL)}).to_numpy(); g = U.bearing_id.to_numpy()
    outer = dict(zip(U.bearing_id, U.fold))
    pred, prob, sel, fo = CE.nested_cv(feats, y, g, outer, n_jobs=NJ)
    P, PF, PG, S, T = [], [], [], [], []
    for n in feats:
        p = pred[n]
        P.append(pd.DataFrame({'model': n, 'file_idx': U.file_idx, 'bearing_id': g, 'fold': fo, 'y': [PB_CL[i] for i in y], 'pred': [PB_CL[i] for i in p],
                               **{f'p_{c}': prob[n][:, i] for i, c in enumerate(PB_CL)}}))
        for f in range(fo.max() + 1):
            m = fo == f; PF.append({'model': n, 'fold': f, **CE.metrics(y[m], p[m], PB_CL), 'C': sel[(n, f)]['C'], 'inner_bal_acc': sel[(n, f)]['inner_bal_acc'],
                                    'at_grid_edge': sel[(n, f)]['at_grid_edge'], 'converged': sel[(n, f)]['inner_all_converged'] and sel[(n, f)]['final_converged']})
        for b in sorted(set(g)):
            m = g == b; PG.append({'model': n, 'bearing_id': b, 'label': PB_CL[y[m][0]], 'fold': int(fo[m][0]), 'n': int(m.sum()), 'accuracy': float(np.mean(p[m] == y[m])),
                                   'majority_pred': PB_CL[np.bincount(p[m], minlength=3).argmax()]})
        pooled = CE.metrics(y, p, PB_CL); fm = pd.DataFrame([r for r in PF if r['model'] == n])
        S.append({'model': n, 'balanced_accuracy': pooled['bal_acc'], 'macro_f1': pooled['macro_f1'], 'accuracy': pooled['accuracy'],
                  'fold_bal_acc_mean': fm.bal_acc.mean(), 'fold_bal_acc_sd': fm.bal_acc.std(), 'confusion': pooled['confusion_rows_true_cols_pred'],
                  **{k: v for k, v in pooled.items() if k.startswith(('precision_', 'recall_', 'f1_'))},
                  'bearing_acc_mean': float(np.mean([r['accuracy'] for r in PG if r['model'] == n])),
                  'n_bearings_majority_wrong': int(sum(r['majority_pred'] != r['label'] for r in PG if r['model'] == n)),
                  'all_converged': bool(fm.converged.all())})
        T += [{'model': n, 'fold': f, 'C': v['C'], 'curve': v['inner_curve']} for (nn, f), v in sel.items() if nn == n]
    return pd.concat(P), pd.DataFrame(PF), pd.DataFrame(PG), pd.DataFrame(S), T


# ---------------- CNC ----------------
CNC_ALPHAS = [float(10 ** k) for k in np.arange(-1, 7.01, 0.5)]; CNC_WS = [0.0, 0.1, 0.2, 0.5, 1.0]


def _tmm(y, p, g): return float(np.mean([np.abs(y[g == t] - p[g == t]).mean() for t in np.unique(g)]))


def _fit_blocks(blocks, w, y, tr, te, a):
    P, Q = [], []
    for X, wt in zip(blocks, w):
        if X is None or wt == 0: continue
        s = StandardScaler().fit(X[tr]); P.append(s.transform(X[tr]) * wt); Q.append(s.transform(X[te]) * wt)
    m = Ridge(alpha=a).fit(np.hstack(P), y[tr]); return m.predict(np.hstack(Q))   # unclipped


def cnc(specs, U, y=None):
    """specs: {name: list of candidate (blocks tuple, weights tuple)}; all candidates x alphas tuned jointly by inner CV.
    plain model = one candidate ((X,), (1.0,)). Ties: earlier candidate (callers order by smaller w), then larger alpha."""
    y = U.CycleToFailureNormalized.to_numpy(float) if y is None else y
    g = U.ToolIndex.to_numpy(); fo = U.fold.to_numpy(); K = fo.max() + 1
    inner = {f: list(GroupKFold(4).split(np.zeros((fo != f).sum()), groups=g[fo != f])) for f in range(K)}
    jobs, keys = [], []
    for n, cands in specs.items():
        for f in range(K):
            tr = np.flatnonzero(fo != f)
            for j, (a_, b_) in enumerate(inner[f]):
                assert not set(g[tr[a_]]) & set(g[tr[b_]])
                for ci, (bl, w) in enumerate(cands):
                    for a in CNC_ALPHAS: keys.append((n, f, j, ci, a)); jobs.append((bl, w, tr[a_], tr[b_], a))
    out = Parallel(n_jobs=NJ)(delayed(_fit_blocks)(bl, w, y, a_, b_, a) for bl, w, a_, b_, a in jobs)
    sc = {}
    for (n, f, j, ci, a), p in zip(keys, out):
        tr = np.flatnonzero(fo != f); te = tr[inner[f][j][1]]
        sc.setdefault((n, f), {}).setdefault((ci, a), []).append(_tmm(y[te], np.clip(p, 0, 1), g[te]))
    tune, fin, fk = {}, [], []
    for (n, f), d in sc.items():
        order = sorted(d, key=lambda k: (k[0], -k[1])); best = order[0]; bv = np.mean(d[best])
        for k in order:
            v = np.mean(d[k])
            if v < bv - 1e-12: best, bv = k, v
        ci, a = best; bl, w = specs[n][ci]
        tune[(n, f)] = {'cand': ci, 'w': list(w), 'alpha': a, 'inner_tool_macro_mae': float(bv), 'alpha_at_grid_edge': a in (CNC_ALPHAS[0], CNC_ALPHAS[-1])}
        tr, te = np.flatnonzero(fo != f), np.flatnonzero(fo == f); assert not set(g[tr]) & set(g[te])
        fin.append((bl, w, tr, te, a)); fk.append((n, te))
    out = Parallel(n_jobs=NJ)(delayed(_fit_blocks)(bl, w, y, tr, te, a) for bl, w, tr, te, a in fin)
    raw = {n: np.full(len(y), np.nan) for n in specs}
    for (n, te), p in zip(fk, out): raw[n][te] = p
    return cnc_metrics(raw, U, y), tune


def to_cls(r): return np.select([r >= 0.75, r >= 0.50, r >= 0.25], [0, 1, 2], 3)


def cnc_metrics(raw, U, y):
    g = U.ToolIndex.to_numpy(); fo = U.fold.to_numpy(); tools = sorted(set(g), key=lambda t: fo[g == t][0])
    P, PG, S = [], [], []
    for n, pr in raw.items():
        assert np.isfinite(pr).all()
        p = np.clip(pr, 0, 1)
        P.append(pd.DataFrame({'model': n, 'ExperimentIndex': U.ExperimentIndex, 'tool_id': g, 'fold': fo, 'cycle_index': U.cycle_index, 'y': y, 'pred': p, 'pred_unclipped': pr}))
        pt = []
        for t in tools:
            m = g == t; e = p[m] - y[m]
            pt.append({'model': n, 'tool_id': t, 'n': int(m.sum()), 'MAE': float(np.abs(e).mean()), 'bias': float(e.mean()),
                       'spearman': spearmanr(p[m], y[m]).statistic if np.std(p[m]) > 0 else np.nan, 'slope': float(np.polyfit(y[m], p[m], 1)[0])})
        PT = pd.DataFrame(pt); PG.append(PT)
        S.append({'model': n, 'tool_macro_mae': PT.MAE.mean(), 'tool_mae_sd': PT.MAE.std(ddof=1), 'pooled_mae': float(np.abs(p - y).mean()),
                  'rmse': float(np.sqrt(np.mean((p - y) ** 2))), 'mean_abs_tool_bias': PT.bias.abs().mean(),
                  'median_within_tool_spearman': float(np.nanmedian(PT.spearman)), 'n_tools_spearman_pos': int((PT.spearman > 0).sum()),
                  'median_within_tool_slope': PT.slope.median(), 'derived_four_class_balanced_accuracy': balanced_accuracy_score(to_cls(y), to_cls(p)),
                  'unclipped_out_of_range_rate': float(np.mean((pr < 0) | (pr > 1)))})
    return pd.concat(P), pd.concat(PG), pd.DataFrame(S)


# ---------------- McMaster ----------------
MC_ALPHAS = [float(10 ** k) for k in np.arange(-3, 5.01, 0.5)]; MC_CELLS = ['m1000', 'm448-N', 'm80']


def mcmaster(featfn, W, names):
    """featfn(name, cell) -> [N,D] feature matrix for that LOCO fold."""
    s = W.soc_pct.to_numpy(float); rows, P, T = [], [], {}
    for c in MC_CELLS:
        part = W[f'part_fold_{c}'].to_numpy(); fi, vi, ti = (np.nonzero(part == q)[0] for q in ('fit', 'val', 'test'))
        assert not set(W.cell_id.values[ti]) & set(W.cell_id.values[np.r_[fi, vi]])
        for n in names:
            F = featfn(n, c); mu, sd = F[fi].mean(0), F[fi].std(0); sd[sd == 0] = 1; Z = (F - mu) / sd
            ym = s[fi].mean(); U_, sv, Vt = np.linalg.svd(Z[fi], full_matrices=False); Uy = U_.T @ (s[fi] - ym)
            tr = []
            for a in MC_ALPHAS:
                w = Vt.T @ (sv / (sv ** 2 + a) * Uy); tr.append({'alpha': a, 'val_mae': float(np.mean(np.abs(Z[vi] @ w + ym - s[vi])))})
            bi = 0
            for j, t in enumerate(tr):
                if t['val_mae'] <= tr[bi]['val_mae'] + 1e-12: bi = j
            a = tr[bi]['alpha']; w = Vt.T @ (sv / (sv ** 2 + a) * Uy); p = Z[ti] @ w + ym; e = p - s[ti]
            T[f'{n}|{c}'] = {'alpha': a, 'at_grid_edge': a in (MC_ALPHAS[0], MC_ALPHAS[-1]), 'n_features': int(F.shape[1]), 'trials': tr}
            rows.append({'model': n, 'cell_id': c, 'mae': float(np.mean(np.abs(e))), 'rmse': float(np.sqrt(np.mean(e ** 2))),
                         'r2': float(1 - np.sum(e ** 2) / np.sum((s[ti] - s[ti].mean()) ** 2)), 'bias': float(e.mean()),
                         'out_of_range_rate': float(np.mean((p < 0) | (p > 100))), 'n': len(ti)})
            P.append(pd.DataFrame({'model': n, 'window_id': W.window_id.values[ti], 'record_id': W.record_id.values[ti], 'cell_id': c, 'y': s[ti], 'pred': p}))
    PG = pd.DataFrame(rows); PP = pd.concat(P)
    S = []
    for n in names:
        d = PG[PG.model == n]; pp = PP[PP.model == n]
        S.append({'model': n, 'cell_macro_mae': d.mae.mean(), 'pooled_mae': float(np.mean(np.abs(pp.pred - pp.y))), 'cell_macro_rmse': d.rmse.mean(),
                  'cell_macro_r2': d.r2.mean(), 'out_of_range_prediction_rate': float(np.mean((pp.pred < 0) | (pp.pred > 100))),
                  **{f'mae_{c}': float(d.mae[d.cell_id == c].iloc[0]) for c in MC_CELLS}})
    return PP, PG, pd.DataFrame(S), T
