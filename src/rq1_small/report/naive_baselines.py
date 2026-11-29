#!/usr/bin/env python3
"""Naive baselines on the evaluation test sets (same splits and scaling as eval_tuned).

Classification: a classifier that ignores the input and predicts class j with probability
q_j = train class proportion ("stratified random"). Expected macro-F1 is reported two ways:
the large-sample value mean_j 2 p_j q_j / (p_j + q_j) (p = test proportions) and the mean over
1,000 simulated draws on the actual test set (zero_division=0 over all classes, as in evaluation).
Expected accuracy is sum_j p_j q_j. Uniform random (q_j = 1/K) and majority-class (train mode)
are given for reference.

Forecasting: last-value persistence, y_hat[t:t+H] = x[t-1] for the whole horizon, on the same
train-standardized values the decoders are scored on. Tetouan zones are averaged.
"""
import json
import sys
from pathlib import Path

import numpy as np

S = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch')
sys.path.insert(0, str(S/'eval_tuned'))
import run_eval_tuned as E                                   # noqa: E402

CLS = ['tep', 'sk_chemical', 'turning_chatter', 'hydraulic_system']
FC = ['samyang', 'appliances_energy', 'tetouan_power', 'coal_fired_boiler']


def macro_f1(y, pred, k):
    f = []
    for j in range(k):
        tp = np.sum((pred == j) & (y == j)); fp = np.sum((pred == j) & (y != j)); fn = np.sum((pred != j) & (y == j))
        d = 2*tp + fp + fn
        f.append(2*tp/d if d else 0.0)
    return float(np.mean(f))


def main():
    p = json.loads((S/'eval_tuned/protocol.json').read_text())
    gt_root = S/'eval_tuned/results/fb14112cabd84c55/A0/seed_42'
    rng = np.random.default_rng(20261102)
    out = {}
    for task in CLS + FC:
        zone = []
        for subtask, ds, meta, kind in E.prepare_task(task, p):
            if kind == 'classification':
                k = meta['num_classes']
                ytr = np.array(ds['train']._labels); yte = np.array(ds['test']._labels)
                if not np.array_equal(yte, np.load(gt_root/subtask/'ground_truth.npy')):
                    raise ValueError(f'{subtask}: regenerated test labels differ from evaluation')
                q = np.bincount(ytr, minlength=k) / len(ytr); pt = np.bincount(yte, minlength=k) / len(yte)
                analytic = float(np.mean([2*a*b/(a+b) if a+b > 0 else 0.0 for a, b in zip(pt, q)]))
                sims = [macro_f1(yte, rng.choice(k, size=len(yte), p=q), k) for _ in range(1000)]
                uni = [macro_f1(yte, rng.integers(0, k, size=len(yte)), k) for _ in range(200)]
                maj = int(np.argmax(q))
                out[task] = {'kind': kind, 'classes': k, 'n_test': int(len(yte)),
                             'stratified_macro_f1': float(np.mean(sims)), 'stratified_macro_f1_sd': float(np.std(sims)),
                             'stratified_macro_f1_analytic': analytic, 'stratified_accuracy': float(np.sum(pt*q)),
                             'uniform_macro_f1': float(np.mean(uni)), 'uniform_accuracy': float(1/k),
                             'majority_macro_f1': macro_f1(yte, np.full(len(yte), maj), k), 'majority_accuracy': float(pt[maj])}
            else:
                test = ds['test']; h = test.horizon
                last = np.array([test.values[t-1] for t in test.starts], dtype=np.float64)
                y = np.stack([test.values[t:t+h] for t in test.starts]).astype(np.float64)
                gt = np.load(gt_root/subtask/'ground_truth.npy').reshape(len(y), -1)
                if not np.allclose(gt, y, atol=1e-5):
                    raise ValueError(f'{subtask}: regenerated targets differ from evaluation')
                err = y - last[:, None]
                zone.append({'mse': float(np.mean(err**2)), 'mae': float(np.mean(np.abs(err))), 'n_test': int(len(y)), 'horizon': h})
        if zone:
            out[task] = {'kind': 'forecasting', 'persistence_mse': float(np.mean([z['mse'] for z in zone])),
                         'persistence_mae': float(np.mean([z['mae'] for z in zone])), 'zones': zone}
        print(task, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[task].items() if k != 'zones'}, flush=True)
    (S/'report/naive_baselines.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
