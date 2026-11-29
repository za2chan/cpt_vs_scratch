"""
Analyze CPT (A1 1e-3, A1 1e-4) and Scratch (A2 1e-3) against the two zero-budget baselines:
  - A0: Public MOMENT-1-small (zero manufacturing budget, general time-series pretraining)
  - R:  Random initialization (zero pretraining budget altogether)
across the 7 pure manufacturing tasks:
  [tep, sk_chemical, hydraulic_system, turning_chatter (chunk_fw), samyang, coal_fired_boiler, mcmaster (SOC MAE)]
Includes point estimates, 95% block-bootstrap CIs, and standardized effect sizes.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

S = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch')
REP = S / 'report'
FE = Path('/mnt/workspace/jaechan_lee/project/final_encoder_evaluation')
OUT_DIR = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')

bm = json.loads((REP / 'bootstrap_main.json').read_text())
cb = json.loads((REP / 'cross_budget.json').read_text())
d_rep = json.loads((REP / 'report_data.json').read_text())

B = [2000, 4000, 8000, 16000, 32000, 64000]

# 1. For Turning Chatter (chunk_fw) on old split, compute vs A0 and vs R with bootstrap CI
EXT = S / 'eval_tuned_ext/results/458db89212175ec7'
meta_tc = np.load(REP / 'id_ood/test_meta/turning_chatter.npz')
y_win = meta_tc['test_label'].astype(np.int64)
run_win = meta_tc['test_run'].astype(np.int64)
files_tc, fidx_tc = np.unique(run_win, return_inverse=True)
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

rng_tc = np.random.default_rng(20261102)
W_tc = rng_tc.multinomial(n_files_tc, np.full(n_files_tc, 1.0 / n_files_tc), size=2000).astype(np.float64)

def get_tc_fw_pt_bt(labs):
    pts, bts = [], []
    for lab in labs:
        sp, sb = [], []
        for hs in (42, 43, 44):
            d = EXT / lab / f'seed_{hs}' / 'turning_chatter'
            pred = np.load(d / 'predictions.npy').astype(np.int64)
            pb_fw = per_file_cm(y_win, pred, fidx_tc, n_files_tc) / cnt_tc[:, None]
            sp.append(float(score_cm(pb_fw.sum(0))))
            sb.append(score_cm(W_tc @ pb_fw))
        pts.append(np.mean(sp))
        bts.append(np.mean(sb, 0))
    return float(np.mean(pts)), np.mean(bts, 0), np.array(pts)

tc_a0_pt, tc_a0_bt, _ = get_tc_fw_pt_bt(['A0'])
tc_r_pt, tc_r_bt, _ = get_tc_fw_pt_bt([f'R_s{s}' for s in range(3)])
tc_cond = {}
for c, pre in [('A1 1e-3', 'A1_lr1e-3'), ('A2 1e-3', 'A2_lr1e-3'), ('A1 1e-4', 'A1_lr1e-4')]:
    for n in B:
        tc_cond[(c, n)] = get_tc_fw_pt_bt([f'{pre}_s{s}_N{n}' for s in range(3)])

# 2. For McMaster SOC MAE, compute vs A0 and vs R with record-block bootstrap CI
from check_7mfg_sig import get_mcm_preds, win_w, mcm_boot_scores, mcm_pt, mcm_bt, mcm_seedpt, mcm_seed_sd
err_a0 = get_mcm_preds('A0')
mcm_a0_pt = float((err_a0 * win_w).sum())
mcm_a0_bt = mcm_boot_scores(err_a0)

r_pts, r_bts = [], []
for s in range(3):
    er = get_mcm_preds(f'R_s{s}')
    r_pts.append(float((er * win_w).sum()))
    r_bts.append(mcm_boot_scores(er))
mcm_r_pt = float(np.mean(r_pts))
mcm_r_bt = np.mean(r_bts, 0)

# 3. Print full comparison vs R (Random Init) and vs A0 (Public MOMENT-small) for all 7 manufacturing tasks
MFG_7 = ['tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter_fw', 'samyang', 'coal_fired_boiler', 'mcmaster_soc']

print('====================================================================================================')
print('PART A: vs ZERO_RANDOM (R) — Does Manufacturing SSL Learn Meaningful Representations from Scratch?')
print('====================================================================================================')
for t in MFG_7:
    if t == 'turning_chatter_fw':
        r_val = tc_r_pt
        a2_64 = tc_cond[('A2 1e-3', 64000)][0]
        a1_best = max(tc_cond[('A1 1e-3', n)][0] for n in B)
        print(f'{t:20s}: R = {r_val:.4f} -> A2@2k = {tc_cond[("A2 1e-3", 2000)][0]:.4f} -> A2@64k = {a2_64:.4f} (Gain +{a2_64-r_val:.4f}) | Best A1(1e-3) = {a1_best:.4f}')
    elif t == 'mcmaster_soc':
        r_val = mcm_r_pt
        a2_64 = mcm_pt[('A2 1e-3', 64000)]
        a1_best = min(mcm_pt[('A1 1e-3', n)] for n in B)
        print(f'{t:20s}: R = {r_val:.4f} -> A2@2k = {mcm_pt[("A2 1e-3", 2000)]:.4f} -> A2@64k = {a2_64:.4f} (Gain +{r_val-a2_64:.4f}) | Best A1(1e-3) = {a1_best:.4f}')
    else:
        r_val = d_rep['refs'][t]['R']
        sgn = 1 if t in ('tep', 'sk_chemical', 'hydraulic_system') else -1
        a2_2 = d_rep['table'][t]['A2 1e-3']['2000'][0]
        a2_64 = d_rep['table'][t]['A2 1e-3']['64000'][0]
        a1_vals = [d_rep['table'][t]['A1 1e-3'][str(n)][0] for n in B]
        a1_best = max(a1_vals) if sgn == 1 else min(a1_vals)
        print(f'{t:20s}: R = {r_val:.4f} -> A2@2k = {a2_2:.4f} -> A2@64k = {a2_64:.4f} (Gain +{sgn*(a2_64-r_val):.4f}) | Best A1(1e-3) = {a1_best:.4f}')

print('\n====================================================================================================')
print('PART B: vs ZERO_BASE (A0, Public MOMENT-small) — Delta (+ = better than A0) & 95% Bootstrap CI')
print('====================================================================================================')
for arm_label in ['A1 1e-3', 'A2 1e-3', 'A1 1e-4']:
    print(f'\n--- {arm_label} vs A0 (+ means {arm_label} beats public MOMENT-small A0; * = 95% CI excludes 0) ---')
    for t in MFG_7:
        cells_str = []
        for i, n in enumerate(B):
            if t == 'turning_chatter_fw':
                pt, bt, _ = tc_cond[(arm_label, n)]
                d0 = pt - tc_a0_pt
                db = bt - tc_a0_bt
                lo, hi = np.percentile(db, [2.5, 97.5])
            elif t == 'mcmaster_soc':
                d0 = mcm_a0_pt - mcm_pt[(arm_label, n)]
                db = mcm_a0_bt - mcm_bt[(arm_label, n)]
                lo, hi = np.percentile(db, [2.5, 97.5])
            else:
                r = bm['comparisons'][f'{arm_label} vs A0'][t][i]
                d0, lo, hi = r['delta'], r['lo'], r['hi']
            sig = '*' if (lo > 0 or hi < 0) else ' '
            cells_str.append(f'{n//1000:2d}k:{d0:+.4f}[{lo:+.4f},{hi:+.4f}]{sig}')
        print(f'{t:20s}: ' + ' | '.join(cells_str))
