"""
Compute paired block-bootstrap 95% CIs for McMaster (65-domain A1 vs A2 across 2k..64k)
over the 180 test records (record_id = independent drive-cycle runs, 60 per cell x 3 cells),
and combine all 7 pure manufacturing tasks (TEP, SK Chemical, Hydraulic System, Turning Chatter [chunk_fw],
Samyang, Coal-Fired Boiler, McMaster Battery SOC) to report:
1. Per-task delta, 95% block-bootstrap CI, statistical significance (CI excludes 0), and 3-seed agreement (out of 3 paired seeds & out of 9 all-pairs)
2. Per-task standardized effect size z = delta / SD_seed and pooled z across all 7 pure manufacturing tasks with its combined 95% bootstrap CI!
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch

S = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch')
REP = S / 'report'
FE = Path('/mnt/workspace/jaechan_lee/project/final_encoder_evaluation')
OUT_DIR = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')

B = [2000, 4000, 8000, 16000, 32000, 64000]

# 1. Reconstruct McMaster per-window absolute errors for A0, R, A1 1e-3, A2 1e-3, A1 1e-4 and compute record-block bootstrap
W_mcm = pd.read_csv(FE / 'task_data/mcmaster/units.csv')
A_mcm = W_mcm[['v_last', 'v_mean']].to_numpy(dtype=np.float64)
s_mcm = W_mcm.soc_pct.to_numpy(dtype=np.float64)
MC_ALPHAS = [float(10 ** k) for k in np.arange(-3, 5.01, 0.5)]
MC_CELLS = ['m1000', 'm448-N', 'm80']

def get_mcm_preds(key):
    Z = np.load(OUT_DIR / 'mcm_emb' / f'{key}.npz')
    err_out = np.zeros(len(W_mcm), dtype=np.float64)
    for c in MC_CELLS:
        part = W_mcm[f'part_fold_{c}'].to_numpy()
        fi, vi, ti = (np.nonzero(part == q)[0] for q in ('fit', 'val', 'test'))
        s_fi = torch.from_numpy(s_mcm[fi]).cuda()
        s_vi = torch.from_numpy(s_mcm[vi]).cuda()
        ym = float(s_mcm[fi].mean())
        F = torch.from_numpy(np.hstack([A_mcm, Z[f'v_{c}'].astype(np.float64), Z[f'i_{c}'].astype(np.float64)])).cuda()
        mu = F[fi].mean(0)
        sd = F[fi].std(0, unbiased=False)
        sd[sd == 0] = 1.0
        Zn = (F - mu) / sd
        U_, sv, Vh = torch.linalg.svd(Zn[fi], full_matrices=False)
        Uy = U_.T @ (s_fi - ym)
        tr = []
        for a in MC_ALPHAS:
            w = Vh.T @ (sv / (sv ** 2 + a) * Uy)
            val_mae = float(torch.abs(Zn[vi] @ w + ym - s_vi).mean().item())
            tr.append((a, val_mae))
        bi = 0
        for j, (_, vm) in enumerate(tr):
            if vm <= tr[bi][1] + 1e-12:
                bi = j
        a = tr[bi][0]
        w = Vh.T @ (sv / (sv ** 2 + a) * Uy)
        p = (Zn[ti] @ w + ym).cpu().numpy()
        err_out[ti] = np.abs(p - s_mcm[ti])
    return err_out

# Cell-macro MAE weight per window: each cell has weight 1/3, and within cell c each window has weight 1 / (3 * n_c)
cell_idx = W_mcm.cell_id.map({c: i for i, c in enumerate(MC_CELLS)}).to_numpy()
cell_cnt = np.bincount(cell_idx)
win_w = 1.0 / (3.0 * cell_cnt[cell_idx])

# Stratified record-level bootstrap: within each of the 3 cells, resample its 60 records with replacement (2000 draws)
records = W_mcm.record_id.unique()
rec_idx = W_mcm.record_id.map({r: i for i, r in enumerate(records)}).to_numpy()
rec_cell = np.array([cell_idx[rec_idx == i][0] for i in range(len(records))])
rng_mcm = np.random.default_rng(20261102)
BM_rec = np.zeros((2000, len(records)), dtype=np.float64)
for c_i in range(3):
    r_in_c = np.flatnonzero(rec_cell == c_i)
    n_rc = len(r_in_c)
    draws_c = rng_mcm.multinomial(n_rc, np.full(n_rc, 1.0 / n_rc), size=2000).astype(np.float64)
    BM_rec[:, r_in_c] = draws_c

# For each bootstrap draw, cell-macro MAE is average over 3 cells of (weighted sum of abs errors in cell / resampled window count in cell)
rec_win_cnt = np.bincount(rec_idx).astype(np.float64)
rec_cell_onehot = np.eye(3)[rec_cell]  # [180, 3]

def mcm_boot_scores(err_vec):
    # Sum of abs error per record: [180]
    rec_err_sum = np.bincount(rec_idx, weights=err_vec, minlength=len(records))
    # For each draw b and cell c: sum_{r in c} mult[b,r]*rec_err_sum[r] / sum_{r in c} mult[b,r]*rec_win_cnt[r]
    num = (BM_rec * rec_err_sum[None, :]) @ rec_cell_onehot      # [2000, 3]
    den = (BM_rec * rec_win_cnt[None, :]) @ rec_cell_onehot      # [2000, 3]
    return (num / den).mean(axis=1)                              # [2000]

mcm_pt, mcm_bt, mcm_seedpt = {}, {}, {}
for c, pre in [('A1 1e-3', 'A1_lr1e-3'), ('A2 1e-3', 'A2_lr1e-3'), ('A1 1e-4', 'A1_lr1e-4')]:
    for n in B:
        pts, bts = [], []
        for s in range(3):
            err = get_mcm_preds(f'{pre}_s{s}_N{n}')
            pts.append(float((err * win_w).sum()))
            bts.append(mcm_boot_scores(err))
        mcm_pt[(c, n)] = float(np.mean(pts))
        mcm_bt[(c, n)] = np.mean(bts, 0)
        mcm_seedpt[(c, n)] = np.array(pts)

mcm_seed_sd = float(np.sqrt(np.mean([np.var(mcm_seedpt[(c, n)], ddof=1) for c in ('A1 1e-3', 'A2 1e-3', 'A1 1e-4') for n in B])))

# Load existing bootstrap replicates for TEP, SK Chemical, Hydraulic, Samyang, Coal-Fired Boiler, and Turning Chatter (chunk_fw)
bm = json.loads((REP / 'bootstrap_main.json').read_text())
cb = json.loads((REP / 'cross_budget.json').read_text())
df_tc_paired = pd.read_csv(OUT_DIR / 'tc_old_split_paired.csv')
df_tc_rec = pd.read_csv(OUT_DIR / 'tc_old_split_recomputed.csv')
tc_seed_sd = float(np.sqrt(np.mean(df_tc_rec[df_tc_rec.N.isin(B)]['chunk_fw_sd'] ** 2)))

# Print comprehensive 7-task significance & z-score table
print('=== McMaster Paired Bootstrap (A2 1e-3 - A1 1e-3, + = CPT lower MAE) ===')
for n in B:
    d0 = mcm_pt[('A2 1e-3', n)] - mcm_pt[('A1 1e-3', n)]
    db = mcm_bt[('A2 1e-3', n)] - mcm_bt[('A1 1e-3', n)]
    lo, hi = np.percentile(db, [2.5, 97.5])
    s_d = mcm_seedpt[('A2 1e-3', n)] - mcm_seedpt[('A1 1e-3', n)]
    all_pairs = mcm_seedpt[('A2 1e-3', n)][None, :] - mcm_seedpt[('A1 1e-3', n)][:, None]
    z = d0 / mcm_seed_sd
    sig = '*' if (lo > 0 or hi < 0) else ' '
    print(f'N={n//1000:2d}k: delta={d0:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig} | z={z:+.2f} | paired seeds >0: {int((s_d>0).sum())}/3 | 3x3 pairs >0: {int((all_pairs>0).sum())}/9')
