"""
Aggregate all 7 pure manufacturing tasks across all 7 budgets (2k, 4k, 8k, 16k, 32k, 64k, 128k)
with 3 pretraining seeds (s0, s1, s2) for A1 1e-3 (CPT) vs A2 1e-3 (Scratch), plus A0 and R references.
Computes:
  - Per-task mean, SD, delta (always + = CPT better), 95% block-bootstrap CI, seed agreement, z-score
  - 7-task summary: simple wins, CI significant (+:-), pooled z-score
  - vs A0 (public MOMENT-small) at 128k
  - Validation reconstruction loss at 128k across 3 seeds
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PRJ = Path('/mnt/workspace/jaechan_lee/project')
S = PRJ / 'cpt_vs_scratch'
ET = S / 'eval_tuned'
ETE = S / 'eval_tuned_ext'
MAIN = ET / 'results/fb14112cabd84c55'
EXT = ETE / 'results/458db89212175ec7'
REP = S / 'report'
FE = PRJ / 'final_encoder_evaluation'
OUT_DIR = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')

B = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
MFG_7 = ['tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter_fw', 'samyang', 'coal_fired_boiler', 'mcmaster_soc']
CLS_SET = {'tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter_fw'}

# 1. Load block IDs for the 5 tasks from bootstrap_ci.py (without reloading huge datasets unnecessarily, or using prepare_task)
import sys
sys.path.insert(0, str(REP))
import bootstrap_ci as BC

p_main = json.loads((ET / 'protocol.json').read_text())
# Only prepare the 5 main/samyang tasks we need (skip appliances & tetouan & turning_chatter which we handle with chunk_fw)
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

# Turning Chatter chunk_fw block setup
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

# McMaster record-block setup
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

def get_mcm_err(key):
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
        tr = [(a, float(torch.abs(Zn[vi] @ (Vh.T @ (sv / (sv ** 2 + a) * Uy)) + ym - s_vi).mean().item())) for a in MC_ALPHAS]
        bi = min(range(len(tr)), key=lambda j: tr[j][1] - 1e-12 * j) # tie -> larger alpha? wait: fe_heads uses <= +1e-12 -> larger alpha
        bi = 0
        for j, (_, vm) in enumerate(tr):
            if vm <= tr[bi][1] + 1e-12:
                bi = j
        a = tr[bi][0]
        w = Vh.T @ (sv / (sv ** 2 + a) * Uy)
        p = (Zn[ti] @ w + ym).cpu().numpy()
        err_out[ti] = np.abs(p - s_mcm[ti])
    return err_out

# Bootstrap draw matrices (2000 draws each, seed 20261102)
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

def eval_cond(t, labs):
    pts, bts = [], []
    for lab in labs:
        sp, sb = [], []
        if t in blocks_5:
            kind, blk, k = blocks_5[t]
            W = W_draws[t]
            for hs in (42, 43, 44):
                pb, _ = BC.per_block(kind, blk, k, MAIN, lab, hs, t)
                sp.append(float(BC.score(kind, k, pb.sum(0))))
                sb.append(BC.score(kind, k, W @ pb))
        elif t == 'turning_chatter_fw':
            W = W_draws[t]
            for hs in (42, 43, 44):
                pred = np.load(EXT / lab / f'seed_{hs}/turning_chatter/predictions.npy').astype(np.int64)
                pb_fw = per_file_cm(y_tc, pred, fidx_tc, n_files_tc) / cnt_tc[:, None]
                sp.append(float(score_cm(pb_fw.sum(0))))
                sb.append(score_cm(W @ pb_fw))
        elif t == 'mcmaster_soc':
            err = get_mcm_err(lab)
            sp.append(float((err * win_w).sum()))
            rec_err_sum = np.bincount(rec_idx, weights=err, minlength=len(records))
            num = (BM_rec * rec_err_sum[None, :]) @ rec_cell_onehot
            den = (BM_rec * rec_win_cnt[None, :]) @ rec_cell_onehot
            sb.append((num / den).mean(axis=1))
        pts.append(np.mean(sp))
        bts.append(np.mean(sb, 0))
    return float(np.mean(pts)), np.mean(bts, 0), np.array(pts)

# Compute all conditions
pt, bt, spt = {}, {}, {}
for t in MFG_7:
    pt[(t, 'A0')], bt[(t, 'A0')], spt[(t, 'A0')] = eval_cond(t, ['A0'])
    pt[(t, 'R')], bt[(t, 'R')], spt[(t, 'R')] = eval_cond(t, [f'R_s{s}' for s in range(3)])
    for c, pre in [('A1 1e-3', 'A1_lr1e-3'), ('A2 1e-3', 'A2_lr1e-3')]:
        for n in B:
            pt[(t, c, n)], bt[(t, c, n)], spt[(t, c, n)] = eval_cond(t, [f'{pre}_s{s}_N{n}' for s in range(3)])

# Compute seed_sd across all 7 budgets (2k..128k) for A1 1e-3 and A2 1e-3
seed_sd = {}
for t in MFG_7:
    seed_sd[t] = float(np.sqrt(np.mean([np.var(spt[(t, c, n)], ddof=1) for c in ('A1 1e-3', 'A2 1e-3') for n in B])))

# Output comprehensive tables
rows_summary = []
for t in MFG_7:
    sgn = 1 if t in CLS_SET else -1
    print(f'\n=== {t} (seed_sd={seed_sd[t]:.5f}, A0={pt[(t, "A0")]:.4f}, R={pt[(t, "R")]:.4f}) ===')
    for n in B:
        a1_m, a1_sd = pt[(t, 'A1 1e-3', n)], float(np.std(spt[(t, 'A1 1e-3', n)], ddof=1))
        a2_m, a2_sd = pt[(t, 'A2 1e-3', n)], float(np.std(spt[(t, 'A2 1e-3', n)], ddof=1))
        d0 = sgn * (a1_m - a2_m)
        db = sgn * (bt[(t, 'A1 1e-3', n)] - bt[(t, 'A2 1e-3', n)])
        lo, hi = map(float, np.percentile(db, [2.5, 97.5]))
        sd_vec = sgn * (spt[(t, 'A1 1e-3', n)] - spt[(t, 'A2 1e-3', n)])
        ag = int(max((sd_vec > 0).sum(), (sd_vec < 0).sum()))
        a1_wins_s = int((sd_vec > 0).sum())
        z = d0 / seed_sd[t]
        sig = '*' if (lo > 0 or hi < 0) else ' '
        # vs A0
        d_a1_a0 = sgn * (a1_m - pt[(t, 'A0')])
        lo1, hi1 = map(float, np.percentile(sgn * (bt[(t, 'A1 1e-3', n)] - bt[(t, 'A0')]), [2.5, 97.5]))
        d_a2_a0 = sgn * (a2_m - pt[(t, 'A0')])
        lo2, hi2 = map(float, np.percentile(sgn * (bt[(t, 'A2 1e-3', n)] - bt[(t, 'A0')]), [2.5, 97.5]))
        print(f'  {n//1000:3d}k | A1={a1_m:.4f}±{a1_sd:.4f} | A2={a2_m:.4f}±{a2_sd:.4f} | '
              f'd={d0:+.4f}[{lo:+.4f},{hi:+.4f}]{sig} ({a1_wins_s}/3) z={z:+.2f} | '
              f'A1-A0={d_a1_a0:+.4f}{"*" if lo1>0 or hi1<0 else " "} | A2-A0={d_a2_a0:+.4f}{"*" if lo2>0 or hi2<0 else " "}')
        rows_summary.append({
            'task': t, 'N': n, 'A1_mean': a1_m, 'A1_sd': a1_sd, 'A2_mean': a2_m, 'A2_sd': a2_sd,
            'delta': d0, 'ci_lo': lo, 'ci_hi': hi, 'sig': sig.strip() == '*', 'a1_seed_wins': a1_wins_s,
            'z': z, 'A1_vs_A0': d_a1_a0, 'A1_vs_A0_sig': lo1 > 0 or hi1 < 0,
            'A2_vs_A0': d_a2_a0, 'A2_vs_A0_sig': lo2 > 0 or hi2 < 0,
        })

df_out = pd.DataFrame(rows_summary)
df_out.to_csv(OUT_DIR / 'summary_7mfg_2k_to_128k.csv', index=False)

print('\n================ 7-TASK POOLED SUMMARY (2k -> 128k, 3-seed) ================')
for n in B:
    sub = df_out[df_out.N == n]
    wins = int((sub.delta > 0).sum())
    sig_pos = int((sub.ci_lo > 0).sum())
    sig_neg = int((sub.ci_hi < 0).sum())
    mean_z = float(sub.z.mean())
    # Pooled z bootstrap CI across the 7 tasks
    zb = np.mean([((1 if t in CLS_SET else -1) * (bt[(t, 'A1 1e-3', n)] - bt[(t, 'A2 1e-3', n)])) / seed_sd[t] for t in MFG_7], axis=0)
    zlo, zhi = map(float, np.percentile(zb, [2.5, 97.5]))
    print(f'N={n//1000:3d}k | CPT wins: {wins}/7 | 95% CI sig (+:-): {sig_pos}:{sig_neg} | Pooled z = {mean_z:+.2f} [{zlo:+.2f}, {zhi:+.2f}]{"*" if zlo>0 or zhi<0 else ""}')

# Validation reconstruction loss at 64k and 128k across 3 seeds
print('\n================ VALIDATION RECONSTRUCTION LOSS (3-seed) ================')
for n in B:
    vals_a1, vals_a2 = [], []
    for s in range(3):
        v1 = {(r['phase'], r['step']): r['val_loss'] for r in map(json.loads, open(S / f'train/runs/main/A1_s{s}_lr1e-3/logs/val_full.jsonl'))}
        v2 = {(r['phase'], r['step']): r['val_loss'] for r in map(json.loads, open(S / f'train/runs/main/A2_s{s}_lr1e-3/logs/val_full.jsonl'))}
        vals_a1.append(v1[(f'decay_N{n:06d}', n)])
        vals_a2.append(v2[(f'decay_N{n:06d}', n)])
    print(f'N={n//1000:3d}k | A1 val={np.mean(vals_a1):.5f}±{np.std(vals_a1, ddof=1):.5f} | '
          f'A2 val={np.mean(vals_a2):.5f}±{np.std(vals_a2, ddof=1):.5f} | A2-A1={np.mean(vals_a2)-np.mean(vals_a1):+.5f}')
