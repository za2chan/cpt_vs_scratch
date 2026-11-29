#!/usr/bin/env python3
"""Best-so-Far (BSF) evaluation for 0.125 (1/8) vs 1.0 (Full) data-scaling experiment.

Matches the exact paper BSF protocol from compute_best_so_far.py & plot_paper_small_z_bsf.py:
  1. Single-Checkpoint Best-so-Far (Global BSF): 1 shared checkpoint n <= B maximizing
     7-task Pooled Mean z vs Vanilla MOMENT-Small (A0 = 0.0), with 95% block-bootstrap CI.
  2. Median z Best-so-Far (outlier-resistant robustness check).
  3. Per-Task Best-so-Far (each task picks its own best checkpoint n <= B), with 95% CI.
  4. 7-Task Mean % Relative Gain vs Vanilla A0 (Global & Per-Task BSF).
  5. Direct 0.125 vs 1.0 BSF overlay figure (Step axis & Epoch axis).
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PRJ = Path('/mnt/workspace/jaechan_lee/project')
S = PRJ / 'cpt_vs_scratch'
DS = S / 'data_scaling_125'
RES125 = DS / 'results'
ET = S / 'eval_tuned'
ETE = S / 'eval_tuned_ext'
MAIN100 = ET / 'results/fb14112cabd84c55'
EXT100 = ETE / 'results/458db89212175ec7'
REP = S / 'report'
FE = PRJ / 'final_encoder_evaluation'
OUT100 = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')

sys.path.insert(0, str(REP))
import bootstrap_ci as BC

MFG_7 = ['tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter_fw', 'samyang', 'coal_fired_boiler', 'mcmaster_soc']
CLS_SET = {'tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter_fw'}
B100 = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
B125 = [1000, 2000, 4000, 8000, 16000, 32000]
SPE125, SPE100 = 736.0, 5890.0

p_main = json.loads((ET / 'protocol.json').read_text())
blocks_5 = {}
for t in ['tep', 'sk_chemical', 'hydraulic_system', 'samyang', 'coal_fired_boiler']:
    subtask, ds, meta, kind = BC.E.prepare_task(t, p_main)[0]
    test = ds['test']
    if kind == 'classification':
        g = np.array([gid for gid, _ in test._index])
        _, b = np.unique(g, return_inverse=True)
        blocks_5[t] = (kind, b, meta['num_classes'])
    else:
        st = np.asarray(test.starts)
        blocks_5[t] = (kind, (st - st.min()) // test.horizon, test.horizon)

meta_tc = np.load(REP / 'id_ood/test_meta/turning_chatter.npz')
y_tc = meta_tc['test_label'].astype(np.int64)
run_tc = meta_tc['test_run'].astype(np.int64)
files_tc, fidx_tc = np.unique(run_tc, return_inverse=True)
n_files_tc = len(files_tc)
cnt_tc = np.bincount(fidx_tc).astype(np.float64)

def per_file_cm(y, p, blk, nb):
    cell = blk * 9 + y * 3 + p
    return np.bincount(cell, minlength=nb * 9).reshape(nb, 9).astype(np.float64)

def score_cm(agg):
    cm = agg.reshape(*agg.shape[:-1], 3, 3)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp, fn = cm.sum(-2) - tp, cm.sum(-1) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return f1.mean(-1)

W_mcm = pd.read_csv(FE / 'task_data/mcmaster/units.csv')
A_mcm = W_mcm[['v_last', 'v_mean']].to_numpy(dtype=np.float64)
s_mcm = W_mcm.soc_pct.to_numpy(dtype=np.float64)
MC_ALPHAS = [float(10 ** k) for k in np.arange(-3, 5.01, 0.5)]
MC_CELLS = ['m1000', 'm448-N', 'm80']
cell_idx = W_mcm.cell_id.map({c: i for i, c in enumerate(MC_CELLS)}).to_numpy()
cell_cnt = np.bincount(cell_idx)
win_w = 1.0 / (3.0 * cell_cnt[cell_idx])
records = W_mcm.record_id.unique()
rec_idx = W_mcm.record_id.map({r: i for i, r in enumerate(records)}).to_numpy()
rec_cell = np.array([cell_idx[rec_idx == i][0] for i in range(len(records))])
rec_win_cnt = np.bincount(rec_idx).astype(np.float64)
rec_cell_onehot = np.eye(3)[rec_cell]

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_mcm_err(emb_dir, key):
    Z = np.load(emb_dir / f'{key}.npz')
    err_out = np.zeros(len(W_mcm), dtype=np.float64)
    for c in MC_CELLS:
        part = W_mcm[f'part_fold_{c}'].to_numpy()
        fi, vi, ti = (np.nonzero(part == q)[0] for q in ('fit', 'val', 'test'))
        s_fi = torch.from_numpy(s_mcm[fi]).to(DEVICE)
        s_vi = torch.from_numpy(s_mcm[vi]).to(DEVICE)
        ym = float(s_mcm[fi].mean())
        F = torch.from_numpy(np.hstack([A_mcm, Z[f'v_{c}'].astype(np.float64), Z[f'i_{c}'].astype(np.float64)])).to(DEVICE)
        mu = F[fi].mean(0)
        sd = F[fi].std(0, unbiased=False)
        sd[sd == 0] = 1.0
        Zn = (F - mu) / sd
        U_, sv, Vh = torch.linalg.svd(Zn[fi], full_matrices=False)
        Uy = U_.T @ (s_fi - ym)
        tr = [(a, float(torch.abs(Zn[vi] @ (Vh.T @ (sv / (sv ** 2 + a) * Uy)) + ym - s_vi).mean().item())) for a in MC_ALPHAS]
        bi = 0
        for j, (_, vm) in enumerate(tr):
            if vm <= tr[bi][1] + 1e-12:
                bi = j
        a = tr[bi][0]
        w = Vh.T @ (sv / (sv ** 2 + a) * Uy)
        p = (Zn[ti] @ w + ym).cpu().numpy()
        err_out[ti] = np.abs(p - s_mcm[ti])
    return err_out

rng = np.random.default_rng(20261102)
W_draws = {}
for t, (kind, blk, k) in blocks_5.items():
    nb = int(blk.max() + 1)
    W_draws[t] = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=2000).astype(np.float64)
W_draws['turning_chatter_fw'] = rng.multinomial(n_files_tc, np.full(n_files_tc, 1.0 / n_files_tc), size=2000).astype(np.float64)
BM_rec = np.zeros((2000, len(records)), dtype=np.float64)
for c_i in range(3):
    r_in_c = np.flatnonzero(rec_cell == c_i)
    BM_rec[:, r_in_c] = rng.multinomial(len(r_in_c), np.full(len(r_in_c), 1.0 / len(r_in_c)), size=2000).astype(np.float64)

def eval_cond(t, labs, main_root, ext_root, mcm_dir):
    pts, bts = [], []
    for lab in labs:
        sp, sb = [], []
        if t in blocks_5:
            kind, blk, k = blocks_5[t]
            W = W_draws[t]
            for hs in (42, 43, 44):
                pb, _ = BC.per_block(kind, blk, k, main_root, lab, hs, t)
                sp.append(float(BC.score(kind, k, pb.sum(0))))
                sb.append(BC.score(kind, k, W @ pb))
        elif t == 'turning_chatter_fw':
            W = W_draws[t]
            for hs in (42, 43, 44):
                pred = np.load(ext_root / lab / f'seed_{hs}/turning_chatter/predictions.npy').astype(np.int64)
                pb_fw = per_file_cm(y_tc, pred, fidx_tc, n_files_tc) / cnt_tc[:, None]
                sp.append(float(score_cm(pb_fw.sum(0))))
                sb.append(score_cm(W @ pb_fw))
        elif t == 'mcmaster_soc':
            err = get_mcm_err(mcm_dir, lab)
            sp.append(float((err * win_w).sum()))
            rec_err_sum = np.bincount(rec_idx, weights=err, minlength=len(records))
            num = (BM_rec * rec_err_sum[None, :]) @ rec_cell_onehot
            den = (BM_rec * rec_win_cnt[None, :]) @ rec_cell_onehot
            sb.append((num / den).mean(axis=1))
        pts.append(np.mean(sp))
        bts.append(np.mean(sb, 0))
    return float(np.mean(pts)), np.mean(bts, 0), np.array(pts)

pt, bt, spt = {}, {}, {}
for t in MFG_7:
    pt[(t, 'A0')], bt[(t, 'A0')], spt[(t, 'A0')] = eval_cond(t, ['A0'], MAIN100, EXT100, OUT100 / 'mcm_emb')
    for arm in ('A1', 'A2'):
        for n in B100:
            pt[(t, '1.0', arm, n)], bt[(t, '1.0', arm, n)], spt[(t, '1.0', arm, n)] = eval_cond(
                t, [f'{arm}_lr1e-3_s{s}_N{n}' for s in range(3)], MAIN100, EXT100, OUT100 / 'mcm_emb')
        for n in B125:
            avail_s = [s for s in range(3) if (RES125 / 'mcm_emb' / f'f0.125_{arm}_s{s}_N{n}.npz').exists()]
            pt[(t, '0.125', arm, n)], bt[(t, '0.125', arm, n)], spt[(t, '0.125', arm, n)] = eval_cond(
                t, [f'f0.125_{arm}_s{s}_N{n}' for s in avail_s], RES125 / 'eval_main', RES125 / 'eval_ext', RES125 / 'mcm_emb')

seed_sd = {t: float(np.sqrt(np.mean([np.var(spt[(t, '1.0', arm, n)], ddof=1) for arm in ('A1', 'A2') for n in B100]))) for t in MFG_7}

def compute_bsf_suite(frac, budgets):
    out = {'frac': frac, 'budgets': budgets, 'global_mean': [], 'global_med': [], 'per_task': [], 'rel_gain': []}
    # Raw z vs A0 and % rel gain vs A0
    Z = {arm: np.zeros((7, len(budgets))) for arm in ('A1', 'A2')}
    RG = {arm: np.zeros((7, len(budgets))) for arm in ('A1', 'A2')}
    for ti, t in enumerate(MFG_7):
        sgn = 1 if t in CLS_SET else -1
        a0 = pt[(t, 'A0')]
        for arm in ('A1', 'A2'):
            for bi, n in enumerate(budgets):
                diff = sgn * (pt[(t, frac, arm, n)] - a0)
                Z[arm][ti, bi] = diff / seed_sd[t]
                RG[arm][ti, bi] = (diff / a0) * 100.0

    # 1. Global Single-Checkpoint BSF (Mean z)
    mean_z = {arm: Z[arm].mean(axis=0) for arm in ('A1', 'A2')}
    med_z = {arm: np.median(Z[arm], axis=0) for arm in ('A1', 'A2')}
    mean_rg = {arm: RG[arm].mean(axis=0) for arm in ('A1', 'A2')}

    for bi, B_max in enumerate(budgets):
        i1 = int(np.argmax(mean_z['A1'][:bi + 1]))
        i2 = int(np.argmax(mean_z['A2'][:bi + 1]))
        n1, n2 = budgets[i1], budgets[i2]
        zb_list, z0_list = [], []
        wins, sp, sn = 0, 0, 0
        for t in MFG_7:
            sgn = 1 if t in CLS_SET else -1
            d0 = sgn * (pt[(t, frac, 'A1', n1)] - pt[(t, frac, 'A2', n2)])
            db = sgn * (bt[(t, frac, 'A1', n1)] - bt[(t, frac, 'A2', n2)])
            lo, hi = np.percentile(db, [2.5, 97.5])
            wins += int(d0 > 0); sp += int(lo > 0); sn += int(hi < 0)
            z0_list.append(d0 / seed_sd[t]); zb_list.append(db / seed_sd[t])
        z0 = float(np.mean(z0_list))
        zlo, zhi = map(float, np.percentile(np.mean(zb_list, axis=0), [2.5, 97.5]))
        out['global_mean'].append({
            'B': B_max, 'best_A1_N': n1, 'best_A2_N': n2,
            'A1_bsf': float(mean_z['A1'][i1]), 'A2_bsf': float(mean_z['A2'][i2]),
            'A1_raw': float(mean_z['A1'][bi]), 'A2_raw': float(mean_z['A2'][bi]),
            'diff_z': z0, 'lo': zlo, 'hi': zhi, 'sig': bool(zlo > 0 or zhi < 0),
            'wins': wins, 'sig_cpt': sp, 'sig_scr': sn,
        })

        # 2. Global Median z BSF
        m1 = int(np.argmax(med_z['A1'][:bi + 1]))
        m2 = int(np.argmax(med_z['A2'][:bi + 1]))
        out['global_med'].append({
            'B': B_max, 'best_A1_N': budgets[m1], 'best_A2_N': budgets[m2],
            'A1_bsf': float(med_z['A1'][m1]), 'A2_bsf': float(med_z['A2'][m2]),
            'A1_raw': float(med_z['A1'][bi]), 'A2_raw': float(med_z['A2'][bi]),
        })

        # 3. Per-Task BSF
        zb_pt, z0_pt, a1_pt, a2_pt = [], [], [], []
        wins_pt, sp_pt, sn_pt = 0, 0, 0
        chosen = {}
        for ti, t in enumerate(MFG_7):
            sgn = 1 if t in CLS_SET else -1
            t1 = int(np.argmax(Z['A1'][ti, :bi + 1]))
            t2 = int(np.argmax(Z['A2'][ti, :bi + 1]))
            tn1, tn2 = budgets[t1], budgets[t2]
            chosen[t] = (tn1, tn2)
            a1_pt.append(Z['A1'][ti, t1]); a2_pt.append(Z['A2'][ti, t2])
            d0 = sgn * (pt[(t, frac, 'A1', tn1)] - pt[(t, frac, 'A2', tn2)])
            db = sgn * (bt[(t, frac, 'A1', tn1)] - bt[(t, frac, 'A2', tn2)])
            lo, hi = np.percentile(db, [2.5, 97.5])
            wins_pt += int(d0 > 0); sp_pt += int(lo > 0); sn_pt += int(hi < 0)
            z0_pt.append(d0 / seed_sd[t]); zb_pt.append(db / seed_sd[t])
        zp = float(np.mean(z0_pt))
        zplo, zphi = map(float, np.percentile(np.mean(zb_pt, axis=0), [2.5, 97.5]))
        out['per_task'].append({
            'B': B_max, 'A1_bsf': float(np.mean(a1_pt)), 'A2_bsf': float(np.mean(a2_pt)),
            'diff_z': zp, 'lo': zplo, 'hi': zphi, 'sig': bool(zplo > 0 or zphi < 0),
            'wins': wins_pt, 'sig_cpt': sp_pt, 'sig_scr': sn_pt, 'chosen': chosen,
        })

        # 4. % Relative Gain BSF (Global & Per-Task)
        r1 = int(np.argmax(mean_rg['A1'][:bi + 1]))
        r2 = int(np.argmax(mean_rg['A2'][:bi + 1]))
        pt_rg1 = float(np.mean([np.max(RG['A1'][ti, :bi + 1]) for ti in range(7)]))
        pt_rg2 = float(np.mean([np.max(RG['A2'][ti, :bi + 1]) for ti in range(7)]))
        out['rel_gain'].append({
            'B': B_max, 'glob_A1': float(mean_rg['A1'][r1]), 'glob_A2': float(mean_rg['A2'][r2]),
            'pt_A1': pt_rg1, 'pt_A2': pt_rg2,
            'raw_A1': float(mean_rg['A1'][bi]), 'raw_A2': float(mean_rg['A2'][bi]),
        })
    return out

res125 = compute_bsf_suite('0.125', B125)
res100 = compute_bsf_suite('1.0', B100)

# Print comprehensive tables
for tag, res, spe in [('0.125 (1.51M, 736 st/ep)', res125, SPE125), ('1.0 (12.06M, 5890 st/ep)', res100, SPE100)]:
    print(f'\n================ {tag}: SINGLE-CHECKPOINT BSF (Mean z vs A0) ================')
    print(f'{"<=B":>6s} {"Ep":>6s} | {"CPT BSF (@N)":>14s} {"Scr BSF (@N)":>14s} | {"Δz [95% CI]":>20s} | {"Wins":>5s} {"Sig":>5s} | {"Med CPT/Scr":>13s} | {"%RG Glob CPT/Scr":>17s}')
    for gm, gd, rg in zip(res['global_mean'], res['global_med'], res['rel_gain']):
        star = '*' if gm['sig'] else ' '
        print(f'{gm["B"]//1000:4d}k {gm["B"]/spe:6.2f} | {gm["A1_bsf"]:+6.2f} (@{gm["best_A1_N"]//1000:3d}k) '
              f'{gm["A2_bsf"]:+6.2f} (@{gm["best_A2_N"]//1000:3d}k) | '
              f'{gm["diff_z"]:+5.2f} [{gm["lo"]:+5.2f},{gm["hi"]:+5.2f}]{star} | '
              f'{gm["wins"]}/7  {gm["sig_cpt"]}:{gm["sig_scr"]} | '
              f'{gd["A1_bsf"]:+6.2f}/{gd["A2_bsf"]:+6.2f} | {rg["glob_A1"]:+6.2f}%/{rg["glob_A2"]:+6.2f}%')

    print(f'\n--- {tag}: PER-TASK BSF (Each task picks its own best <= B) ---')
    for pt_r, rg in zip(res['per_task'], res['rel_gain']):
        star = '*' if pt_r['sig'] else ' '
        print(f'  <={pt_r["B"]//1000:3d}k ({pt_r["B"]/spe:5.2f}ep) | CPT={pt_r["A1_bsf"]:+5.2f} Scr={pt_r["A2_bsf"]:+5.2f} | '
              f'Δz={pt_r["diff_z"]:+5.2f} [{pt_r["lo"]:+5.2f},{pt_r["hi"]:+5.2f}]{star} | wins={pt_r["wins"]}/7 sig={pt_r["sig_cpt"]}:{pt_r["sig_scr"]} | '
              f'%RG={rg["pt_A1"]:+6.2f}%/{rg["pt_A2"]:+6.2f}%')

# Direct ceiling comparisons (0.125 Peak BSF vs 1.0 Peak BSF)
print('\n================ DIRECT CEILING COMPARISONS (BSF) ================')
def pair_z(f1, a1, n1, f2, a2, n2):
    z0s, zbs = [], []
    w, sp, sn = 0, 0, 0
    for t in MFG_7:
        sgn = 1 if t in CLS_SET else -1
        d0 = sgn * (pt[(t, f1, a1, n1)] - pt[(t, f2, a2, n2)])
        db = sgn * (bt[(t, f1, a1, n1)] - bt[(t, f2, a2, n2)])
        lo, hi = np.percentile(db, [2.5, 97.5])
        w += int(d0 > 0); sp += int(lo > 0); sn += int(hi < 0)
        z0s.append(d0 / seed_sd[t]); zbs.append(db / seed_sd[t])
    zb = np.mean(zbs, axis=0)
    zlo, zhi = map(float, np.percentile(zb, [2.5, 97.5]))
    return float(np.mean(z0s)), zlo, zhi, (zlo > 0 or zhi < 0), w, sp, sn

for label, args in [
    ('1.0 Peak CPT (32k) vs 0.125 Peak CPT (16k)',       ('1.0', 'A1', 32000, '0.125', 'A1', 16000)),
    ('1.0 Peak Scr (64k) vs 0.125 Peak Scr (32k)',       ('1.0', 'A2', 64000, '0.125', 'A2', 32000)),
    ('0.125 Peak CPT (16k) vs 0.125 Peak Scr (32k)',     ('0.125', 'A1', 16000, '0.125', 'A2', 32000)),
    ('1.0 Peak CPT (32k) vs 1.0 Peak Scr (64k)',         ('1.0', 'A1', 32000, '1.0', 'A2', 64000)),
]:
    z, lo, hi, sig, w, sp, sn = pair_z(*args)
    print(f'  {label:46s} | Δz={z:+.2f} [{lo:+.2f}, {hi:+.2f}]{"*" if sig else " "} | wins={w}/7 sig({sp}:{sn})')

# Save JSON
(RES125 / 'bsf_0125_vs_100.json').write_text(json.dumps({'0.125': res125, '1.0': res100}, indent=2))

# Plot 2-panel BSF comparison (Step axis vs Epoch axis)
C_CPT, C_SCR, C_A0 = '#0072B2', '#D55E00', '#334155'
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True, gridspec_kw={'wspace': 0.10})

for ax, mode in [(ax1, 'step'), (ax2, 'epoch')]:
    ax.axhline(0.0, color=C_A0, ls='--', lw=1.2, alpha=0.8)
    ax.grid(True, ls='--', alpha=0.28)
    for res, spe, ls, alpha, lw, tag in [
        (res100, SPE100, '-',  1.0,  2.6, '1.0 (12.06M)'),
        (res125, SPE125, '--', 0.95, 2.3, '0.125 (1.51M)'),
    ]:
        xs = np.array([r['B'] / (1000.0 if mode == 'step' else spe) for r in res['global_mean']])
        y1 = np.array([r['A1_bsf'] for r in res['global_mean']])
        y2 = np.array([r['A2_bsf'] for r in res['global_mean']])
        ax.plot(xs, y1, color=C_CPT, ls=ls, lw=lw, alpha=alpha, marker='o', ms=6.2, label=f'{tag} CPT (A1) BSF')
        ax.plot(xs, y2, color=C_SCR, ls=ls, lw=lw, alpha=alpha, marker='s', ms=5.8, label=f'{tag} Scratch (A2) BSF')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('Max Budget B (k steps)' if mode == 'step' else 'Max Data Repetitions (epochs)')
    ax.set_title('(A) Single-Checkpoint Best-so-Far by Steps' if mode == 'step' else '(B) Single-Checkpoint Best-so-Far by Epochs', fontweight='bold')

ax1.set_ylabel('7-Task Pooled Mean z vs. Vanilla MOMENT-Small (A0 = 0.0)')
ax1.set_ylim(-5.0, 1.45)
ax2.legend(loc='lower right', fontsize=8.8, frameon=True, facecolor='white')
fig.suptitle('Data Scaling (0.125 vs 1.0) under Single-Checkpoint Best-so-Far Protocol (7 Pure Mfg Tasks)',
             fontsize=12.8, fontweight='bold', y=1.01)
out_fig = RES125 / 'figures' / 'bsf_0125_vs_100.png'
fig.savefig(out_fig, dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'\nSaved {out_fig}')
