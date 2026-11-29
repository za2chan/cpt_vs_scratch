#!/usr/bin/env python3
"""Analyze 0.125 (1/8) vs 1.0 RQ1 results:
  1) Validation reconstruction loss curves (check whether val loss rises = memorization).
  2) Per-task metrics + 7-task pooled z-score (using exact RQ1 1.0 seed_sd & turning_chatter_fw).
  3) Overlay plots of pooled z and val loss on BOTH Step axis and Epoch axis.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRJ = Path('/mnt/workspace/jaechan_lee/project')
S = PRJ / 'cpt_vs_scratch'
HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
REP = S / 'report'
RQ1_CSV = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom/summary_7mfg_2k_to_128k.csv')

BUDGETS_125 = [1000, 2000, 4000, 8000, 16000, 32000]
BUDGETS_100 = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
SPE_125 = 736.0    # 1 epoch at 0.125 (~1.51M / 2048)
SPE_100 = 5890.0   # 1 epoch at 1.0   (~12.06M / 2048)

MFG_7 = [
    ('tep',                'eval_main', 'macro_f1',       +1),
    ('sk_chemical',        'eval_main', 'macro_f1',       +1),
    ('hydraulic_system',   'eval_main', 'macro_f1',       +1),
    ('turning_chatter_fw', 'eval_ext',  'chunk_fw_f1',    +1),
    ('samyang',            'eval_main', 'mse',            -1),
    ('coal_fired_boiler',  'eval_main', 'mse',            -1),
    ('mcmaster_soc',       'mcm_res',   'cell_macro_mae', -1),
]


def load_tc_meta():
    meta = np.load(REP / 'id_ood/test_meta/turning_chatter.npz')
    y_tc = meta['test_label'].astype(np.int64)
    run_tc = meta['test_run'].astype(np.int64)
    files_tc, fidx_tc = np.unique(run_tc, return_inverse=True)
    n_files = len(files_tc)
    cnt = np.bincount(fidx_tc).astype(np.float64)
    return y_tc, fidx_tc, n_files, cnt


def score_tc_fw(pred, y_tc, fidx_tc, n_files, cnt):
    cell = fidx_tc * 9 + y_tc * 3 + pred.astype(np.int64)
    pb = np.bincount(cell, minlength=n_files * 9).reshape(n_files, 9).astype(np.float64)
    agg = (pb / cnt[:, None]).sum(0).reshape(3, 3)
    tp = np.diag(agg)
    fp, fn = agg.sum(0) - tp, agg.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return float(f1.mean())


def read_metric_125(label, task, root_name, mkey, tc_meta):
    if root_name == 'mcm_res':
        p = RES / 'mcm_res' / f'{label}.json'
        return float(json.loads(p.read_text())[mkey]) if p.exists() else None
    if task == 'turning_chatter_fw':
        eroot = RES / 'eval_ext' / label
        if not eroot.exists():
            return None
        y_tc, fidx_tc, n_files, cnt = tc_meta
        vals = []
        for hs in (42, 43, 44):
            pf = eroot / f'seed_{hs}/turning_chatter/predictions.npy'
            if pf.exists():
                vals.append(score_tc_fw(np.load(pf), y_tc, fidx_tc, n_files, cnt))
        return float(np.mean(vals)) if len(vals) == 3 else None
    mdir = RES / root_name / label
    if not mdir.exists():
        return None
    vals = []
    for hs in (42, 43, 44):
        rf = mdir / f'seed_{hs}/{task}/results.json'
        if rf.exists():
            d = json.loads(rf.read_text())
            v = d.get(mkey)
            if v is None and isinstance(d.get('test'), dict):
                v = d['test'].get(mkey)
            if v is None:
                for k in (mkey, 'test_macro_f1', 'test_mse', 'f1_macro'):
                    if k in d:
                        v = d[k]
                        break
            if v is not None:
                vals.append(float(v))
    return float(np.mean(vals)) if len(vals) == 3 else None


def read_val_loss_map(run_dir):
    p = Path(run_dir) / 'logs' / 'val_full.jsonl'
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('val_loss') is not None:
            out[(r['phase'], r['step'])] = float(r['val_loss'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = ap.parse_args()
    seeds = sorted(set(args.seeds))

    # Load 1.0 RQ1 reference & exact seed_sd per task
    rq1 = pd.read_csv(RQ1_CSV)
    seed_sd = {}
    for task, _, _, _ in MFG_7:
        sub = rq1[rq1['task'] == task]
        # Exact same pooled within-condition SD used in RQ1 pooled z: z = delta / seed_sd
        ratios = (sub['delta'] / sub['z']).replace([np.inf, -np.inf], np.nan).dropna()
        seed_sd[task] = float(ratios.median())

    rq1_pooled = rq1.groupby('N')['z'].mean().reindex(BUDGETS_100)

    # 1. Validation Reconstruction Loss (0.125 vs 1.0)
    print('\n================ 1. VAL RECONSTRUCTION LOSS (0.125, full 750k val) ================')
    val_rows_125 = []
    for n in BUDGETS_125:
        v1s, v2s = [], []
        for s in seeds:
            m1 = read_val_loss_map(HERE / f'runs/f0.125_A1_s{s}')
            m2 = read_val_loss_map(HERE / f'runs/f0.125_A2_s{s}')
            k = (f'decay_N{n:06d}', n)
            if k in m1:
                v1s.append(m1[k])
            if k in m2:
                v2s.append(m2[k])
        if v1s or v2s:
            a1m = float(np.mean(v1s)) if v1s else np.nan
            a2m = float(np.mean(v2s)) if v2s else np.nan
            gap = a2m - a1m if (v1s and v2s) else np.nan
            print(f'  N={n:6d} ({n/SPE_125:5.2f} ep) | A1={a1m:.5f} (n={len(v1s)}) | '
                  f'A2={a2m:.5f} (n={len(v2s)}) | A2-A1={gap:+.5f}')
            val_rows_125.append({'N': n, 'ep': n / SPE_125, 'A1_val': a1m, 'A2_val': a2m, 'n_s': min(len(v1s), len(v2s))})

    val_rows_100 = []
    for n in BUDGETS_100:
        v1s, v2s = [], []
        for s in (0, 1, 2):
            m1 = read_val_loss_map(S / f'train/runs/main/A1_s{s}_lr1e-3')
            m2 = read_val_loss_map(S / f'train/runs/main/A2_s{s}_lr1e-3')
            k = (f'decay_N{n:06d}', n)
            if k in m1:
                v1s.append(m1[k])
            if k in m2:
                v2s.append(m2[k])
        if v1s and v2s:
            val_rows_100.append({'N': n, 'ep': n / SPE_100, 'A1_val': float(np.mean(v1s)), 'A2_val': float(np.mean(v2s))})

    # 2. 7-Task Pooled Z (0.125)
    tc_meta = load_tc_meta()
    print('\n================ 2. 7-TASK POOLED Z (0.125, using RQ1 1.0 seed_sd) ================')
    detail_rows = []
    pooled_rows = []
    for n in BUDGETS_125:
        zs = []
        wins = 0
        avail_tasks = 0
        for task, rname, mkey, sgn in MFG_7:
            a1s, a2s = [], []
            for s in seeds:
                v1 = read_metric_125(f'f0.125_A1_s{s}_N{n}', task, rname, mkey, tc_meta)
                v2 = read_metric_125(f'f0.125_A2_s{s}_N{n}', task, rname, mkey, tc_meta)
                if v1 is not None and v2 is not None:
                    a1s.append(v1)
                    a2s.append(v2)
            if a1s and a2s:
                avail_tasks += 1
                m1, m2 = float(np.mean(a1s)), float(np.mean(a2s))
                delta = sgn * (m1 - m2)
                z = delta / seed_sd[task]
                zs.append(z)
                if delta > 0:
                    wins += 1
                detail_rows.append({
                    'N': n, 'ep': n / SPE_125, 'task': task, 'n_seeds': len(a1s),
                    'A1_mean': m1, 'A2_mean': m2, 'delta': delta, 'z': z,
                })
        if avail_tasks == 7:
            pz = float(np.mean(zs))
            n_s_min = min(r['n_seeds'] for r in detail_rows if r['N'] == n)
            print(f'  N={n:6d} ({n/SPE_125:5.2f} ep) | seeds={n_s_min} | A1 wins={wins}/7 | Pooled z = {pz:+.2f}')
            pooled_rows.append({'N': n, 'ep': n / SPE_125, 'n_seeds': n_s_min, 'wins': wins, 'pooled_z': pz})
        elif avail_tasks > 0:
            print(f'  N={n:6d} ({n/SPE_125:5.2f} ep) | partial ({avail_tasks}/7 tasks complete)')

    fig_dir = RES / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    if detail_rows:
        pd.DataFrame(detail_rows).to_csv(RES / 'summary_0125_per_task.csv', index=False)
    if pooled_rows:
        pd.DataFrame(pooled_rows).to_csv(RES / 'summary_0125_pooled_z.csv', index=False)
    if val_rows_125:
        pd.DataFrame(val_rows_125).to_csv(RES / 'val_loss_0125.csv', index=False)

    # 3. Overlay Plots: Pooled Z (Step axis vs Epoch axis)
    if pooled_rows:
        df125 = pd.DataFrame(pooled_rows)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
        for ax, mode in zip(axes, ('step', 'epoch')):
            x100 = np.array(BUDGETS_100) / (1000.0 if mode == 'step' else SPE_100)
            x125 = df125['N'].to_numpy() / (1000.0 if mode == 'step' else SPE_125)
            ax.axhline(0, color='#475569', lw=1.0, ls='--')
            ax.plot(x100, rq1_pooled.values, 'o-', color='#0072B2', lw=2.2, ms=6, label='1.0 (12.06M, 3 seeds)')
            ax.plot(x125, df125['pooled_z'].values, 's--', color='#D55E00', lw=2.2, ms=6.5, label='0.125 (1.51M)')
            ax.set_xscale('log', base=2)
            ax.set_xlabel('Budget (k steps)' if mode == 'step' else 'Data Repetitions (epochs)')
            ax.set_title('Aligned by Optimizer Steps' if mode == 'step' else 'Aligned by Epochs')
            ax.grid(True, alpha=0.25)
            ax.legend(frameon=True, fontsize=9)
        axes[0].set_ylabel('Pooled Z-score (CPT A1 − Scratch A2)')
        fig.suptitle('0.125 vs 1.0: Step-Axis vs Epoch-Axis Alignment (7 Pure Mfg Tasks)', fontsize=12, fontweight='bold')
        fig.tight_layout()
        out_p = fig_dir / 'pooled_z_step_vs_epoch.png'
        fig.savefig(out_p, dpi=180)
        plt.close(fig)
        print(f'Saved {out_p}')

    # 4. Val Reconstruction Loss Plot (check memorization)
    if val_rows_125 and val_rows_100:
        v125 = pd.DataFrame(val_rows_125)
        v100 = pd.DataFrame(val_rows_100)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
        for ax, mode in zip(axes, ('step', 'epoch')):
            x100 = v100['N'] / 1000.0 if mode == 'step' else v100['ep']
            x125 = v125['N'] / 1000.0 if mode == 'step' else v125['ep']
            ax.plot(x100, v100['A1_val'], 'o-', color='#0072B2', alpha=0.55, label='1.0 A1 (CPT)')
            ax.plot(x100, v100['A2_val'], 'o:', color='#D55E00', alpha=0.55, label='1.0 A2 (Scratch)')
            ax.plot(x125, v125['A1_val'], 's-', color='#0072B2', lw=2.2, label='0.125 A1 (CPT)')
            ax.plot(x125, v125['A2_val'], 's--', color='#D55E00', lw=2.2, label='0.125 A2 (Scratch)')
            ax.set_xscale('log', base=2)
            ax.set_xlabel('Budget (k steps)' if mode == 'step' else 'Data Repetitions (epochs)')
            ax.set_title('Val Loss by Steps' if mode == 'step' else 'Val Loss by Epochs')
            ax.grid(True, alpha=0.25)
            ax.legend(frameon=True, fontsize=8.5)
        axes[0].set_ylabel('Full Val Reconstruction MSE (750k windows)')
        fig.suptitle('Validation Reconstruction Loss: 0.125 vs 1.0 (Memorization Check)', fontsize=12, fontweight='bold')
        fig.tight_layout()
        out_v = fig_dir / 'val_loss_0125_vs_100.png'
        fig.savefig(out_v, dpi=180)
        plt.close(fig)
        print(f'Saved {out_v}')


if __name__ == '__main__':
    main()
