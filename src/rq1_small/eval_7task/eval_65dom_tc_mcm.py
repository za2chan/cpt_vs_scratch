"""
Evaluate the 65-domain (awesome_windows v3) CPT vs Scratch checkpoints across budgets 2k..64k
on:
1. McMaster Tesla 2170 Battery SOC regression (final_encoder_evaluation protocol: LOCO 3-fold, AVIcat features, Ridge)
2. Turning Chatter classification:
   (a) New protocol (turning_chatter_eval: 10x5-fold StratifiedGroupKFold on chunks, L2 LogisticRegression, chunk_fw primary metric + file + chunk)
   (b) Existing eval_tuned_ext saved window predictions recomputed with file-weighted (chunk_fw-style) macro-F1
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PRJ = Path('/mnt/workspace/jaechan_lee/project')
FE = PRJ / 'final_encoder_evaluation'
TC = PRJ / 'turning_chatter_eval'
CPT_RUNS = PRJ / 'cpt_vs_scratch/train/runs/main'
OUT_DIR = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / 'tc_emb').mkdir(exist_ok=True)
(OUT_DIR / 'tc_oof').mkdir(exist_ok=True)
(OUT_DIR / 'mcm_emb').mkdir(exist_ok=True)

sys.path.insert(0, str(FE / 'scripts'))
import fe_common as FC
import fe_heads as FH

sys.path.insert(0, str(PRJ / 'downstream_pilots'))
from common_eval import nested_cv

BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000]
EXT_BUDGETS = [76700, 96000, 128000]

# Build checkpoint list for 65-domain models
# Seed 0, 1, 2 for 2k..64k (A1_lr1e-3, A2_lr1e-3, A1_lr1e-4) + R_s1, R_s2 + v3_small + 76.7k/96k/128k seed 0
def get_checkpoints():
    ckpts = {}
    # Baselines: A0 == ZERO_BASE@N000000, R_s0 == ZERO_RANDOM@N000000
    ckpts['A0'] = ('ZERO_BASE@N000000', str(CPT_RUNS / 'A1_s0_lr1e-3/models/model_N000000.pth'))
    ckpts['R_s0'] = ('ZERO_RANDOM@N000000', str(CPT_RUNS / 'A2_s0_lr1e-3/models/model_N000000.pth'))
    ckpts['R_s1'] = (None, str(CPT_RUNS / 'A2_s1_lr1e-3/models/model_N000000.pth'))
    ckpts['R_s2'] = (None, str(CPT_RUNS / 'A2_s2_lr1e-3/models/model_N000000.pth'))
    ckpts['v3_small'] = (None, str(PRJ / 'final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_small/checkpoint_moment_joint_final.pth'))
    for arm, lr in [('A1', '1e-3'), ('A2', '1e-3'), ('A1', '1e-4')]:
        for s in (0, 1, 2):
            for n in BUDGETS:
                key = f'{arm}_lr{lr}_s{s}_N{n}'
                p = CPT_RUNS / f'{arm}_s{s}_lr{lr}/models/model_N{n:06d}.pth'
                assert p.exists(), f'Missing {p}'
                ckpts[key] = (None, str(p))
        for n in EXT_BUDGETS:
            key = f'{arm}_lr{lr}_s0_N{n}'
            p = CPT_RUNS / f'{arm}_s0_lr{lr}/models/model_N{n:06d}.pth'
            if p.exists():
                ckpts[key] = (None, str(p))
    return ckpts

CKPTS = get_checkpoints()
print(f'Total checkpoints registered: {len(CKPTS)}', flush=True)

# Load task data once
W_mcm = pd.read_csv(FE / 'task_data/mcmaster/units.csv')
tj_mcm = json.load(open(FE / 'task_data/mcmaster/task.json'))
Xv_mcm = np.load(tj_mcm['Xv'])
Xi_mcm = np.load(tj_mcm['Xi'])
A_mcm = W_mcm[['v_last', 'v_mean']].to_numpy()

W_tc = np.load(TC / 'data/windows.npy')
N_tc, K_tc, L_tc = W_tc.shape
flat_tc = W_tc.reshape(-1, L_tc)
U_tc = pd.read_csv(TC / 'data/units.csv')
B_tc = np.load(TC / 'data/baselines.npz')

# Step 1: Extract embeddings (GPU) for both McMaster and Turning Chatter in a single model load per checkpoint
t_start = time.time()
for idx, (key, (alias, path)) in enumerate(CKPTS.items()):
    mcm_f = OUT_DIR / 'mcm_emb' / f'{key}.npz'
    tc_f = OUT_DIR / 'tc_emb' / f'{key}.npz'
    if alias is not None:
        # Link or copy from existing verified cache
        if not mcm_f.exists():
            src_mcm = FE / 'embedding_cache/mcmaster' / f'{alias}.npz'
            if src_mcm.exists():
                os.symlink(src_mcm, mcm_f)
        if not tc_f.exists():
            src_tc = TC / 'emb_cache' / f'{alias}.npz'
            if src_tc.exists():
                os.symlink(src_tc, tc_f)
    if mcm_f.exists() and tc_f.exists():
        continue

    t0 = time.time()
    model = FC.R.load_encoder({'size': 'small', 'hf_revision': FC.REV['small']}, path)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 0 and not model.training

    if not mcm_f.exists():
        out_m = {}
        for ch, X in (('v', Xv_mcm), ('i', Xi_mcm)):
            for c in ['m1000', 'm448-N', 'm80']:
                fit = (W_mcm[f'part_fold_{c}'] == 'fit').to_numpy()
                mu, sd = float(X[fit].mean()), float(X[fit].std())
                out_m[f'{ch}_{c}'] = FC.enc_windows(model, ((X - mu) / sd).astype(np.float32))
                out_m[f'scaler_{ch}_{c}'] = np.array([mu, sd])
        FC.atomic_save(mcm_f, **out_m, unit_id=W_mcm.window_id.to_numpy().astype(str), group_id=W_mcm.cell_id.to_numpy().astype(str))

    if not tc_f.exists():
        E_tc = FC.enc_windows(model, flat_tc).astype(np.float64).reshape(N_tc, K_tc, -1).mean(1)
        assert np.isfinite(E_tc).all()
        FC.atomic_save(tc_f, emb=E_tc)

    del model
    torch.cuda.empty_cache()
    print(f'[{idx+1}/{len(CKPTS)}] Embedded {key} in {time.time()-t0:.1f}s', flush=True)

print(f'All embeddings ready in {time.time()-t_start:.1f}s', flush=True)

# Step 2: Evaluate McMaster SOC regression (fast SVD ridge) for all checkpoints
t0 = time.time()
mcm_rows = []
mcm_preds = {}
for idx, key in enumerate(CKPTS):
    Z = np.load(OUT_DIR / 'mcm_emb' / f'{key}.npz')
    assert (Z['unit_id'] == W_mcm.window_id.to_numpy().astype(str)).all()
    def featfn(n, c):
        return np.hstack([A_mcm, Z[f'v_{c}'].astype(np.float64), Z[f'i_{c}'].astype(np.float64)])
    PP, PG, S, T = FH.mcmaster(featfn, W_mcm, ['moment'])
    for r in S.to_dict('records'):
        mcm_rows.append({'key': key, **r})
    pm = PP[PP.model == 'moment'].sort_values('window_id')
    mcm_preds[key] = (pm.pred.to_numpy(), pm.y.to_numpy(), pm.cell_id.to_numpy(), pm.record_id.to_numpy())
    if (idx + 1) % 10 == 0:
        print(f'McMaster [{idx+1}/{len(CKPTS)}] {time.time()-t0:.1f}s', flush=True)

df_mcm = pd.DataFrame(mcm_rows)
df_mcm.to_csv(OUT_DIR / 'mcmaster_all_65dom.csv', index=False)
print('McMaster evaluation complete -> mcmaster_all_65dom.csv', flush=True)
