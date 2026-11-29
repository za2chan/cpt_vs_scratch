#!/usr/bin/env python3
"""
Compute best-so-far (cumulative maximum up to budget B) comparison between
CPT (A1 1e-3) and Scratch (A2 1e-3) across the 7 pure manufacturing tasks
(2k -> 128k, 3 seeds), using the exact same block-bootstrap draws and seed_sd
as aggregate_2k_to_128k.py.

Computes:
  1. Same-budget baseline (reproducing fig1_hero_pooled_z exactly)
  2. Per-task Best-So-Far (Oracle early stopping per task, fixed-checkpoint paired bootstrap)
  3. Per-task Best-So-Far (Inside-bootstrap max sensitivity check)
  4. Global Single-Checkpoint Best-So-Far (1 shared checkpoint per method maximizing
     7-task mean standardized score relative to A0 up to budget B)
  5. Full 7x7 Cross-Budget Pooled z matrix (CPT@N1 vs Scratch@N2)
"""
import json
import sys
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
SRC_OUT = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')
MY_OUT = Path('/mnt/workspace/jaechan_lee/project/turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task')
# Turning Chatter on Q2 protocol (10x5 StratifiedGroupKFold OOF, nested L2 LR, chunk_fw Macro-F1)
TCQ = Path('/mnt/workspace/jaechan_lee/project/turning_chatter_eval')
TC_OOF = TCQ / 'results/q1_on_q2_protocol/oof'
MY_OUT.mkdir(parents=True, exist_ok=True)

B = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
MFG_7 = ['tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter_fw', 'samyang', 'coal_fired_boiler', 'mcmaster_soc']
CLS_SET = {'tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter_fw'}

sys.path.insert(0, str(REP))
import bootstrap_ci as BC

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

U_tc = pd.read_csv(TCQ / 'data/units.csv')
yq_tc = U_tc.y.to_numpy().astype(np.int64)
fq_files = U_tc.file.unique()
fq_idx = U_tc.file.map({f: i for i, f in enumerate(fq_files)}).to_numpy()
fq_n = len(fq_files)
fq_cnt = np.bincount(fq_idx).astype(np.float64)

def tc_q2_key(lab):
    if lab == 'A0':
        return 'A1_s0_lr1e-3@N000000'
    arm, lr, s, n = lab.split('_')  # e.g. A1_lr1e-3_s1_N2000
    return f"{arm}_{s}_{lr}@N{int(n[1:]):06d}"

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_mcm_err(key):
    Z = np.load(SRC_OUT / 'mcm_emb' / f'{key}.npz')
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
# old TC draw above is kept only to preserve the RNG stream of the other tasks.
W_draws['turning_chatter_fw'] = np.random.default_rng(20261124).multinomial(
    fq_n, np.full(fq_n, 1.0 / fq_n), size=2000).astype(np.float64)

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
            P = np.load(TC_OOF / f'emb__{tc_q2_key(lab)}.npz')['prob']  # (10 reps, n, 3)
            for q in P:  # mean over 10 CV repetitions (= Q2 chunk_fw)
                pb_fw = per_file_cm(yq_tc, q.argmax(1).astype(np.int64), fq_idx, fq_n) / fq_cnt[:, None]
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

pt, bt, spt = {}, {}, {}
for t in MFG_7:
    pt[(t, 'A0')], bt[(t, 'A0')], spt[(t, 'A0')] = eval_cond(t, ['A0'])
    for c, pre in [('A1 1e-3', 'A1_lr1e-3'), ('A2 1e-3', 'A2_lr1e-3')]:
        for n in B:
            pt[(t, c, n)], bt[(t, c, n)], spt[(t, c, n)] = eval_cond(t, [f'{pre}_s{s}_N{n}' for s in range(3)])

seed_sd = {}
for t in MFG_7:
    seed_sd[t] = float(np.sqrt(np.mean([np.var(spt[(t, c, n)], ddof=1) for c in ('A1 1e-3', 'A2 1e-3') for n in B])))

results = {'budgets': B, 'tasks': MFG_7, 'seed_sd': seed_sd}

# -------------------------------------------------------------------------
# 1. Same-budget (verify exact match with fig1)
# -------------------------------------------------------------------------
print("=== 1. SAME-BUDGET COMPARISON (Original Fig 1) ===")
same_rows = []
for n in B:
    zb_list, z0_list = [], []
    wins, sig_pos, sig_neg = 0, 0, 0
    for t in MFG_7:
        sgn = 1 if t in CLS_SET else -1
        d0 = sgn * (pt[(t, 'A1 1e-3', n)] - pt[(t, 'A2 1e-3', n)])
        db = sgn * (bt[(t, 'A1 1e-3', n)] - bt[(t, 'A2 1e-3', n)])
        lo, hi = map(float, np.percentile(db, [2.5, 97.5]))
        wins += int(d0 > 0)
        sig_pos += int(lo > 0)
        sig_neg += int(hi < 0)
        z0_list.append(d0 / seed_sd[t])
        zb_list.append(db / seed_sd[t])
    z0 = float(np.mean(z0_list))
    zb = np.mean(zb_list, axis=0)
    zlo, zhi = map(float, np.percentile(zb, [2.5, 97.5]))
    sig = zlo > 0 or zhi < 0
    print(f"N={n//1000:3d}k | z={z0:+.2f} [{zlo:+.2f}, {zhi:+.2f}]{'*' if sig else ' '} | wins={wins}/7 | sig={sig_pos}:{sig_neg}")
    same_rows.append({'N': n, 'z': z0, 'lo': zlo, 'hi': zhi, 'sig': sig, 'wins': wins, 'sig_cpt': sig_pos, 'sig_scr': sig_neg})
results['same_budget'] = same_rows

# -------------------------------------------------------------------------
# 2. Per-Task Best-So-Far (Fixed selected checkpoint paired bootstrap)
# -------------------------------------------------------------------------
print("\n=== 2. PER-TASK BEST-SO-FAR (Each task picks its own best n <= B for CPT and Scratch) ===")
pt_bsf_rows = []
pt_bsf_detail = []
for b_idx, B_max in enumerate(B):
    avail = B[:b_idx + 1]
    zb_list, z0_list = [], []
    wins, sig_pos, sig_neg = 0, 0, 0
    for t in MFG_7:
        sgn = 1 if t in CLS_SET else -1
        best_a1 = max(avail, key=lambda n: sgn * pt[(t, 'A1 1e-3', n)])
        best_a2 = max(avail, key=lambda n: sgn * pt[(t, 'A2 1e-3', n)])
        d0 = sgn * (pt[(t, 'A1 1e-3', best_a1)] - pt[(t, 'A2 1e-3', best_a2)])
        db = sgn * (bt[(t, 'A1 1e-3', best_a1)] - bt[(t, 'A2 1e-3', best_a2)])
        lo, hi = map(float, np.percentile(db, [2.5, 97.5]))
        wins += int(d0 > 0)
        sig_pos += int(lo > 0)
        sig_neg += int(hi < 0)
        zt = d0 / seed_sd[t]
        z0_list.append(zt)
        zb_list.append(db / seed_sd[t])
        pt_bsf_detail.append({
            'B': B_max, 'task': t, 'best_A1_N': best_a1, 'best_A2_N': best_a2,
            'A1_val': pt[(t, 'A1 1e-3', best_a1)], 'A2_val': pt[(t, 'A2 1e-3', best_a2)],
            'delta': d0, 'lo': lo, 'hi': hi, 'sig': (lo > 0 or hi < 0), 'z': zt
        })
    z0 = float(np.mean(z0_list))
    zb = np.mean(zb_list, axis=0)
    zlo, zhi = map(float, np.percentile(zb, [2.5, 97.5]))
    sig = zlo > 0 or zhi < 0
    print(f"B<={B_max//1000:3d}k | z={z0:+.2f} [{zlo:+.2f}, {zhi:+.2f}]{'*' if sig else ' '} | wins={wins}/7 | sig={sig_pos}:{sig_neg}")
    pt_bsf_rows.append({'N': B_max, 'z': z0, 'lo': zlo, 'hi': zhi, 'sig': sig, 'wins': wins, 'sig_cpt': sig_pos, 'sig_scr': sig_neg})
results['per_task_bsf'] = pt_bsf_rows
results['per_task_bsf_detail'] = pt_bsf_detail

print("\n--- Per-Task Best-So-Far Detail at B <= 64k and B <= 128k ---")
for B_check in [32000, 64000, 128000]:
    print(f"  [B <= {B_check//1000}k]")
    for r in pt_bsf_detail:
        if r['B'] == B_check:
            star = '*' if r['sig'] else ' '
            print(f"    {r['task']:20s} | A1@{r['best_A1_N']//1000:3d}k={r['A1_val']:.4f} vs A2@{r['best_A2_N']//1000:3d}k={r['A2_val']:.4f} | d={r['delta']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]{star} | z={r['z']:+.2f}")

# -------------------------------------------------------------------------
# 3. Per-Task Best-So-Far (Inside-bootstrap max sensitivity check)
# -------------------------------------------------------------------------
print("\n=== 3. PER-TASK BEST-SO-FAR (Inside-Bootstrap Max Sensitivity Check) ===")
pt_inboot_rows = []
for b_idx, B_max in enumerate(B):
    avail = B[:b_idx + 1]
    zb_list, z0_list = [], []
    sig_pos, sig_neg = 0, 0
    for t in MFG_7:
        sgn = 1 if t in CLS_SET else -1
        m1_pt = max(sgn * pt[(t, 'A1 1e-3', n)] for n in avail)
        m2_pt = max(sgn * pt[(t, 'A2 1e-3', n)] for n in avail)
        d0 = m1_pt - m2_pt
        m1_bt = np.max(np.stack([sgn * bt[(t, 'A1 1e-3', n)] for n in avail], axis=0), axis=0)
        m2_bt = np.max(np.stack([sgn * bt[(t, 'A2 1e-3', n)] for n in avail], axis=0), axis=0)
        db = m1_bt - m2_bt
        lo, hi = map(float, np.percentile(db, [2.5, 97.5]))
        sig_pos += int(lo > 0)
        sig_neg += int(hi < 0)
        z0_list.append(d0 / seed_sd[t])
        zb_list.append(db / seed_sd[t])
    z0 = float(np.mean(z0_list))
    zb = np.mean(zb_list, axis=0)
    zlo, zhi = map(float, np.percentile(zb, [2.5, 97.5]))
    sig = zlo > 0 or zhi < 0
    print(f"B<={B_max//1000:3d}k | z={z0:+.2f} [{zlo:+.2f}, {zhi:+.2f}]{'*' if sig else ' '} | sig={sig_pos}:{sig_neg}")
    pt_inboot_rows.append({'N': B_max, 'z': z0, 'lo': zlo, 'hi': zhi, 'sig': sig, 'sig_cpt': sig_pos, 'sig_scr': sig_neg})
results['per_task_bsf_inboot'] = pt_inboot_rows

# -------------------------------------------------------------------------
# 4. Global Single-Checkpoint Best-So-Far (1 shared encoder checkpoint per method)
#    Score of encoder (c, n) = mean over 7 tasks of sgn*(score(c,n) - score(A0))/seed_sd[t]
# -------------------------------------------------------------------------
print("\n=== 4. GLOBAL SINGLE-CHECKPOINT PERFORMANCE (Mean z vs A0 across 7 tasks) ===")
glob_score = {}
for c in ('A1 1e-3', 'A2 1e-3'):
    vals = []
    for n in B:
        g = float(np.mean([(1 if t in CLS_SET else -1) * (pt[(t, c, n)] - pt[(t, 'A0')]) / seed_sd[t] for t in MFG_7]))
        glob_score[(c, n)] = g
        vals.append(f"{n//1000}k:{g:+.2f}")
    print(f"  {c:8s} | " + "  ".join(vals))

print("\n=== 4b. GLOBAL SINGLE-CHECKPOINT BEST-SO-FAR (1 shared checkpoint <= B per method) ===")
glob_bsf_rows = []
for b_idx, B_max in enumerate(B):
    avail = B[:b_idx + 1]
    best_a1 = max(avail, key=lambda n: glob_score[('A1 1e-3', n)])
    best_a2 = max(avail, key=lambda n: glob_score[('A2 1e-3', n)])
    zb_list, z0_list = [], []
    wins, sig_pos, sig_neg = 0, 0, 0
    for t in MFG_7:
        sgn = 1 if t in CLS_SET else -1
        d0 = sgn * (pt[(t, 'A1 1e-3', best_a1)] - pt[(t, 'A2 1e-3', best_a2)])
        db = sgn * (bt[(t, 'A1 1e-3', best_a1)] - bt[(t, 'A2 1e-3', best_a2)])
        lo, hi = map(float, np.percentile(db, [2.5, 97.5]))
        wins += int(d0 > 0)
        sig_pos += int(lo > 0)
        sig_neg += int(hi < 0)
        z0_list.append(d0 / seed_sd[t])
        zb_list.append(db / seed_sd[t])
    z0 = float(np.mean(z0_list))
    zb = np.mean(zb_list, axis=0)
    zlo, zhi = map(float, np.percentile(zb, [2.5, 97.5]))
    sig = zlo > 0 or zhi < 0
    print(f"B<={B_max//1000:3d}k | A1@{best_a1//1000:3d}k vs A2@{best_a2//1000:3d}k | z={z0:+.2f} [{zlo:+.2f}, {zhi:+.2f}]{'*' if sig else ' '} | wins={wins}/7 | sig={sig_pos}:{sig_neg}")
    glob_bsf_rows.append({
        'N': B_max, 'best_A1_N': best_a1, 'best_A2_N': best_a2,
        'z': z0, 'lo': zlo, 'hi': zhi, 'sig': sig, 'wins': wins, 'sig_cpt': sig_pos, 'sig_scr': sig_neg
    })
results['global_bsf'] = glob_bsf_rows

# -------------------------------------------------------------------------
# 5. Full 7x7 Cross-Budget Pooled z Matrix (CPT@N1 vs Scratch@N2)
# -------------------------------------------------------------------------
print("\n=== 5. FULL 7x7 CROSS-BUDGET POOLED Z MATRIX (Rows=CPT N1, Cols=Scratch N2) ===")
hdr = "         " + "".join(f"  A2 {n//1000:3d}k  " for n in B)
print(hdr)
cross_mat = []
for n1 in B:
    row_str = f"A1 {n1//1000:3d}k  "
    row_data = []
    for n2 in B:
        zb_list, z0_list = [], []
        for t in MFG_7:
            sgn = 1 if t in CLS_SET else -1
            d0 = sgn * (pt[(t, 'A1 1e-3', n1)] - pt[(t, 'A2 1e-3', n2)])
            db = sgn * (bt[(t, 'A1 1e-3', n1)] - bt[(t, 'A2 1e-3', n2)])
            z0_list.append(d0 / seed_sd[t])
            zb_list.append(db / seed_sd[t])
        z0 = float(np.mean(z0_list))
        zb = np.mean(zb_list, axis=0)
        zlo, zhi = map(float, np.percentile(zb, [2.5, 97.5]))
        star = '*' if (zlo > 0 or zhi < 0) else ' '
        row_str += f"  {z0:+5.2f}{star}   "
        row_data.append({'N1': n1, 'N2': n2, 'z': z0, 'lo': zlo, 'hi': zhi, 'sig': (zlo > 0 or zhi < 0)})
    print(row_str)
    cross_mat.append(row_data)
results['cross_matrix'] = cross_mat

(MY_OUT / 'best_so_far_results_q2tc.json').write_text(json.dumps(results, indent=2))
print(f"\nSaved full JSON results to {MY_OUT / 'best_so_far_results_q2tc.json'}")


# -------------------------------------------------------------------------
# 6. New 7-task summary CSV: original rows, turning_chatter_fw rows replaced (Q2 protocol)
# -------------------------------------------------------------------------
orig = pd.read_csv(SRC_OUT / 'summary_7mfg_2k_to_128k.csv')
t = 'turning_chatter_fw'
rows = []
for n in B:
    a1, a2, a0 = spt[(t, 'A1 1e-3', n)], spt[(t, 'A2 1e-3', n)], pt[(t, 'A0')]
    db = bt[(t, 'A1 1e-3', n)] - bt[(t, 'A2 1e-3', n)]
    lo, hi = map(float, np.percentile(db, [2.5, 97.5]))
    lo1, hi1 = map(float, np.percentile(bt[(t, 'A1 1e-3', n)] - bt[(t, 'A0')], [2.5, 97.5]))
    lo2, hi2 = map(float, np.percentile(bt[(t, 'A2 1e-3', n)] - bt[(t, 'A0')], [2.5, 97.5]))
    d0 = pt[(t, 'A1 1e-3', n)] - pt[(t, 'A2 1e-3', n)]
    rows.append({'task': t, 'N': n, 'A1_mean': a1.mean(), 'A1_sd': a1.std(ddof=1), 'A2_mean': a2.mean(), 'A2_sd': a2.std(ddof=1),
                 'delta': d0, 'ci_lo': lo, 'ci_hi': hi, 'sig': lo > 0 or hi < 0, 'a1_seed_wins': int((a1 - a2 > 0).sum()),
                 'z': d0 / seed_sd[t], 'A1_vs_A0': a1.mean() - a0, 'A1_vs_A0_sig': lo1 > 0 or hi1 < 0,
                 'A2_vs_A0': a2.mean() - a0, 'A2_vs_A0_sig': lo2 > 0 or hi2 < 0})
new_tc = pd.DataFrame(rows)
out = pd.concat([orig[orig.task != t], new_tc]).set_index('task').loc[orig.task.unique()].reset_index()
out.to_csv(MY_OUT / 'summary_7mfg_2k_to_128k_q2tc.csv', index=False)
print(f"\nTC A0 (Q2) = {pt[(t, 'A0')]:.4f} | TC seed_sd = {seed_sd[t]:.5f}")
print(new_tc.round(4).to_string(index=False))
print(f"Saved {MY_OUT / 'summary_7mfg_2k_to_128k_q2tc.csv'}")
