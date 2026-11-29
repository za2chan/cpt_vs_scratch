#!/usr/bin/env python3
"""RBF-SVM (MOMENT protocol, option c) vs Table 7 linear decoder on the classification tasks.

SVM: eval_svm/results/4427a3b031dbf01b/<label>/svm/<task>/ (deterministic, one fit per encoder).
Linear: Table 7 results (turning_chatter: extended-grid re-evaluation), 3 head seeds per encoder.
Both are recomputed from saved test predictions with the same paired block bootstrap as
bootstrap_ci.py (blocks = test groups; one draw per task shared by every model and both protocols;
per draw a condition's score is the mean over its models). Writes svm_compare.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as BC                                     # noqa: E402

S = BC.S
SVM = S/'eval_svm/results/4427a3b031dbf01b'
EXT = S/'eval_tuned_ext/results/458db89212175ec7'
TASKS = ['tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter']
CONDS = ['A1 1e-3', 'A2 1e-3', 'A1 1e-4']
B = BC.B


def confusion(blk, k, y, pred):
    nb = blk.max()+1
    return np.bincount(blk*k*k + y*k + pred, minlength=nb*k*k).reshape(nb, k*k).astype(np.float64)


def main():
    L = BC.labels()
    rng = np.random.default_rng(BC.SEED)
    out = {'tasks': TASKS, 'budgets': B, 'n_boot': BC.N_BOOT, 'point': {}, 'seed': {}, 'ci': {}, 'svm_C': {}, 'val_test': {}}
    for t in TASKS:
        lin_root = EXT if t == 'turning_chatter' else BC.MAIN
        groups = np.load(SVM/'A0/svm'/t/'test_groups.npy')
        _, blk = np.unique(groups, return_inverse=True)
        k = json.loads((BC.MAIN/'data'/t/'data.json').read_text())['num_classes']
        W = rng.multinomial(blk.max()+1, np.full(blk.max()+1, 1/(blk.max()+1)), size=BC.N_BOOT).astype(np.float64)
        y_ref = np.load(SVM/'A0/svm'/t/'ground_truth.npy')
        per_model = {}                                        # (proto, label) -> (point, boot[N_BOOT])
        Cs = []
        for cond, labs in L.items():
            for lab in labs:
                d = SVM/lab/'svm'/t
                y = np.load(d/'ground_truth.npy'); assert np.array_equal(y, y_ref)
                cm = confusion(blk, k, y, np.load(d/'predictions.npy'))
                r = json.loads((d/'results.json').read_text())
                assert abs(BC.score('classification', k, cm.sum(0)) - r['macro_f1']) < 1e-9
                per_model[('svm', lab)] = (r['macro_f1'], BC.score('classification', k, W @ cm))
                Cs.append((str(r['selected_C']), r['selected_C_at_grid_edge'], r['val_macro_f1'], r['macro_f1']))
                pts, bts = [], []
                for hs in (42, 43, 44):
                    pb, yl = BC.per_block('classification', blk, k, lin_root, lab, hs, t)
                    assert np.array_equal(yl, y_ref), f'{t} {lab}: linear ground truth differs'
                    pts.append(BC.score('classification', k, pb.sum(0))); bts.append(BC.score('classification', k, W @ pb))
                per_model[('linear', lab)] = (float(np.mean(pts)), np.mean(bts, 0))
        out['svm_C'][t] = {'edge_rate': float(np.mean([c[1] for c in Cs])),
                           'counts': {c: sum(x[0] == c for x in Cs) for c in sorted({x[0] for x in Cs}, key=lambda s: float(s))}}
        out['val_test'][t] = float(np.corrcoef([c[2] for c in Cs], [c[3] for c in Cs])[0, 1])
        for proto in ('svm', 'linear'):
            P = out['point'].setdefault(proto, {}).setdefault(t, {})
            Sd = out['seed'].setdefault(proto, {}).setdefault(t, {})
            boot = {}
            for cond, labs in L.items():
                key = cond if isinstance(cond, str) else f'{cond[0]}|{cond[1]}'
                vals = [per_model[(proto, l)][0] for l in labs]
                P[key] = [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None]
                boot[cond] = np.mean([per_model[(proto, l)][1] for l in labs], 0)
                if isinstance(cond, tuple):
                    Sd[key] = [float(v) for v in vals]
            C = out['ci'].setdefault(proto, {}).setdefault(t, {})
            for x, z in [('A1 1e-3', 'A2 1e-3'), ('A1 1e-3', 'A0'), ('A2 1e-3', 'A0'), ('A1 1e-4', 'A0'), ('A1 1e-4', 'A2 1e-3')]:
                rows = []
                for n in B:
                    kz = (z, n) if z != 'A0' else 'A0'
                    dd = boot[(x, n)] - boot[kz]
                    d0 = np.mean([per_model[(proto, l)][0] for l in L[(x, n)]]) - np.mean([per_model[(proto, l)][0] for l in L[kz]])
                    lo, hi = np.percentile(dd, [2.5, 97.5])
                    rows.append([float(d0), float(lo), float(hi)])
                C[f'{x} vs {z}'] = rows
        D = out.setdefault('svm_minus_linear', {}).setdefault(t, {})
        for cond, labs in L.items():
            key = cond if isinstance(cond, str) else f'{cond[0]}|{cond[1]}'
            dd = np.mean([per_model[('svm', l)][1] - per_model[('linear', l)][1] for l in labs], 0)
            d0 = np.mean([per_model[('svm', l)][0] - per_model[('linear', l)][0] for l in labs])
            D[key] = [float(d0), *map(float, np.percentile(dd, [2.5, 97.5]))]
        print(f'done {t}: {blk.max()+1} blocks, C edge {out["svm_C"][t]["edge_rate"]:.0%}, val-test r {out["val_test"][t]:.2f}', flush=True)
    (Path(__file__).resolve().parent/'svm_compare.json').write_text(json.dumps(out, indent=1))

    def sig(r):
        return '+' if r[1] > 0 else '-' if r[2] < 0 else '·'
    for proto in ('svm', 'linear'):
        print(f'\n[{proto}] point macro-F1 (A0 | A1 1e-3 / A2 1e-3 per N) and CI sign A1-A2, A1-A0, A2-A0')
        for t in TASKS:
            P = out['point'][proto][t]; C = out['ci'][proto][t]
            print(f"  {t:17s} A0 {P['A0'][0]:.3f} R {P['R'][0]:.3f} v3 {P['v3_small'][0]:.3f} | " +
                  ' '.join(f"{P[f'A1 1e-3|{n}'][0]:.3f}/{P[f'A2 1e-3|{n}'][0]:.3f}" for n in B))
            print(' '*20 + 'A1-A2 ' + ''.join(sig(r) for r in C['A1 1e-3 vs A2 1e-3']) + '  A1-A0 ' +
                  ''.join(sig(r) for r in C['A1 1e-3 vs A0']) + '  A2-A0 ' + ''.join(sig(r) for r in C['A2 1e-3 vs A0']))
    print('\nSVM - linear (A0, R, v3):', {t: {c: round(out['svm_minus_linear'][t][c][0], 3) for c in ['A0', 'R', 'v3_small']} for t in TASKS})


if __name__ == '__main__':
    main()
