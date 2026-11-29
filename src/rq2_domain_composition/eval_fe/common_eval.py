"""Shared group-CV evaluation for the Paderborn / CNC pilots (same classifier as battery_mcmaster/soc4_pilot):
StandardScaler (fit on training units only) + sklearn LogisticRegression(L2, multinomial lbfgs, max_iter 20000, tol 1e-6),
C grid 10^[-4:0.5:3]. C chosen by inner StratifiedGroupKFold over the outer-training groups only (mean inner balanced
accuracy; ties -> smaller C), then refit on all outer-training units. Test folds are never used for any selection."""
import json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
CS = [float(10**k) for k in np.arange(-4, 3.01, 0.5)]; MAXIT = 20000

def group_folds(groups, glabel, k, seeds=range(42, 142)):
    """Outer folds over groups. groups: unique group ids; glabel: their class (for groups with one class) .
    Takes the first seed whose every test fold contains every class (decided from labels only)."""
    g = np.asarray(groups); y = np.asarray(glabel); ncls = len(set(y))
    for s in seeds:
        f = np.full(len(g), -1)
        for i, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=s).split(g, y, g)): f[te] = i
        if all(len(set(y[f == i])) == ncls for i in range(k)): return dict(zip(g, f)), s
    raise RuntimeError('no valid stratified group split')

def _fit(Z, y, tr, te, C):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', ConvergenceWarning)
        sc = StandardScaler().fit(Z[tr]); m = LogisticRegression(C=C, max_iter=MAXIT, tol=1e-6).fit(sc.transform(Z[tr]), y[tr])
    conv = int(m.n_iter_.max()) < MAXIT and not any(issubclass(x.category, ConvergenceWarning) for x in w)
    return m.classes_, m.predict_proba(sc.transform(Z[te])), conv

def nested_cv(feats, y, g, outer, k_inner=4, inner_seed=42, n_jobs=48):
    """feats: {name: [N,D]}; y: [N] int; g: [N] group id; outer: {group: fold}. Returns per-feature predictions + tuning."""
    fo = np.array([outer[x] for x in g]); K = fo.max()+1; jobs, keys = [], []
    inner = {}
    for f in range(K):
        tr = np.flatnonzero(fo != f); gt = g[tr]; ug = np.unique(gt)
        gl = np.array([np.bincount(y[tr][gt == u]).argmax() for u in ug])  # group's majority class (for stratification only)
        sk = StratifiedGroupKFold(k_inner, shuffle=True, random_state=inner_seed)
        inner[f] = [(tr[np.isin(gt, ug[a])], tr[np.isin(gt, ug[b])]) for a, b in sk.split(ug, gl, ug)]
        assert all(len(set(g[a]) & set(g[b])) == 0 for a, b in inner[f])
    for name, Z in feats.items():
        for f in range(K):
            for j, (a, b) in enumerate(inner[f]):
                for C in CS: keys.append((name, f, j, C)); jobs.append((Z, a, b, C))
    out = Parallel(n_jobs=n_jobs)(delayed(_fit)(Z, y, a, b, C) for Z, a, b, C in jobs)
    tune = {}
    for (name, f, j, C), (cls, P, conv) in zip(keys, out):
        b = inner[f][j][1]; ba = balanced_accuracy_score(y[b], cls[P.argmax(1)])
        tune.setdefault((name, f), {}).setdefault(C, []).append((ba, conv))
    final_jobs, fk = [], []
    sel = {}
    for (name, f), d in tune.items():
        means = [(C, float(np.mean([v[0] for v in d[C]]))) for C in CS]; best = means[0]
        for c, m in means:
            if m > best[1] + 1e-12: best = (c, m)
        sel[(name, f)] = {'C': best[0], 'inner_bal_acc': best[1], 'inner_curve': means, 'inner_all_converged': all(v[1] for C in CS for v in d[C]),
                          'at_grid_edge': best[0] in (CS[0], CS[-1])}
        tr, te = np.flatnonzero(fo != f), np.flatnonzero(fo == f)
        assert len(set(g[tr]) & set(g[te])) == 0
        final_jobs.append((feats[name], tr, te, best[0])); fk.append((name, f, te))
    out = Parallel(n_jobs=n_jobs)(delayed(_fit)(Z, y, tr, te, C) for Z, tr, te, C in final_jobs)
    pred = {name: np.full(len(y), -1) for name in feats}; prob = {name: np.zeros((len(y), len(np.unique(y)))) for name in feats}
    for (name, f, te), (cls, P, conv) in zip(fk, out):
        pred[name][te] = cls[P.argmax(1)]
        pp = np.zeros((len(te), len(np.unique(y)))); pp[:, cls] = P; prob[name][te] = pp
        sel[(name, f)]['final_converged'] = conv
    return pred, prob, sel, fo

def nested_condition_select(sel, names, K):
    """Per outer fold, the feature set with the highest inner-CV balanced accuracy (ties -> first in names)."""
    out = {}
    for f in range(K):
        best = names[0]
        for n in names:
            if sel[(n, f)]['inner_bal_acc'] > sel[(best, f)]['inner_bal_acc'] + 1e-12: best = n
        out[f] = best
    return out

def metrics(y, p, classes):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(len(classes)), zero_division=0)
    d = {'bal_acc': balanced_accuracy_score(y, p), 'macro_f1': f1_score(y, p, average='macro', labels=range(len(classes)), zero_division=0),
         'accuracy': float(np.mean(y == p)), 'n': int(len(y))}
    for i, c in enumerate(classes): d.update({f'precision_{c}': pr[i], f'recall_{c}': rc[i], f'f1_{c}': f1[i], f'support_{c}': int(sup[i])})
    d['confusion_rows_true_cols_pred'] = json.dumps(confusion_matrix(y, p, labels=range(len(classes))).tolist())
    return d

def plot_cms(cms, classes, titles, path, suptitle):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(cms); fig, axs = plt.subplots(1, n, figsize=(3.6*n+0.6, 3.9), squeeze=False); axs = axs[0]
    for ax, cm, t in zip(axs, cms, titles):
        cm = np.asarray(cm); rn = cm/np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rn, cmap='Blues', vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f'{cm[i, j]}\n{rn[i, j]*100:.0f}%', ha='center', va='center', fontsize=8, color='white' if rn[i, j] > .55 else '#1f2933')
        ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=30, ha='right', fontsize=8); ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel('predicted', fontsize=8); ax.set_title(t, fontsize=9)
        for s in ax.spines.values(): s.set_visible(False)
    axs[0].set_ylabel('true', fontsize=8); fig.suptitle(suptitle, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
