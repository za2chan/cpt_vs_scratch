#!/usr/bin/env python3
"""Internal representation diagnostics for MOMENT-1-Large 0->2k CPT checkpoints
vs. Step 0 (Public Large) and Public MOMENT-1-Small reference.

Measures across the 6 canonical downstream test sets (fixed deterministic subsets):
  1. Drift vs Step 0 (Public Large):
     - Standard & debiased Linear CKA (both head_feat and enc_d, plus layer-wise depth profile)
     - Dual-anchor CKA vs Step 2000 (stable) & Label-CKA / Target Alignment CKA(K_t, K_Y)
     - Sample-wise cosine similarity cos(z_t(x_i), z_0(x_i)) & relative L2 shift
  2. Effective dimensionality & Isotropy:
     - Effective rank (Roy & Vetterli 2007: exp(SV entropy)), normalized erank, SV entropy,
       participation ratio, top-1 / top-5 / top-10 explained variance ratios
     - Raw & centered mean pairwise cosine similarity (Ethayarajh 2019 anisotropy),
       isotropy_raw = 1 - mean_cos_raw, and Mu & Viswanath partition-function isotropy
     - Within-window patch diversity (mean pairwise cos across P=64 patches & within-window var frac)
  3. Embedding L2 norm distribution:
     - Mean, std, CV, median, p05, p95, p95/p05 ratio
     - DC / common-mode ratio ||mean(z)||_2 / mean(||z_i||_2)
  4. Layer-wise relative L2 weight drift ||w_t - w_0|| / ||w_0|| across all 24 T5 blocks.

Saves CSVs to <out_dir> (and mirrors to <mirror_dir>).
"""
import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', '/mnt/workspace/jaechan_lee/.cache/huggingface')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
PRJ = Path('/mnt/workspace/jaechan_lee/project')
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PRJ / 'final_retrain_v3_eval'))
sys.path.insert(0, str(PRJ / 'cpt_vs_scratch/eval_tuned'))

import eval_large_ckpt_fast as FAST_EVAL  # noqa: E402
import run_eval_tuned as R  # noqa: E402
import run_v3_eval as VE  # noqa: E402
from fast_t5 import patch_t5_fast  # noqa: E402
from momentfm.utils.masking import Masking  # noqa: E402

DEFAULT_STEPS = [0, 50, 100, 200, 400, 600, 800, 1000, 1500, 2000]
TASKS_6 = ['tep', 'hydraulic_system', 'turning_chatter', 'samyang', 'coal_fired_boiler', 'mcmaster']
SELECTED_LARGE_BLOCKS = [0, 3, 7, 11, 15, 19, 23]
SELECTED_SMALL_BLOCKS = [0, 1, 3, 5, 7]


# ── Linear Algebra & Geometry Metrics ────────────────────────────────────────

def linear_cka_from_grams(K: np.ndarray, L: np.ndarray) -> tuple[float, float]:
    """Standard and unbiased (Song et al. 2012) Linear CKA from [N, N] Gram matrices."""
    n = K.shape[0]
    K = K.astype(np.float64, copy=False)
    L = L.astype(np.float64, copy=False)

    K_c = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    L_c = L - L.mean(axis=0, keepdims=True) - L.mean(axis=1, keepdims=True) + L.mean()
    hsic_kl = float(np.sum(K_c * L_c))
    hsic_kk = float(np.sum(K_c * K_c))
    hsic_ll = float(np.sum(L_c * L_c))
    cka_std = hsic_kl / np.sqrt(max(hsic_kk * hsic_ll, 1e-30))

    if n >= 4:
        def _hsic_u(A, B):
            A0 = A.copy()
            B0 = B.copy()
            np.fill_diagonal(A0, 0.0)
            np.fill_diagonal(B0, 0.0)
            t1 = np.sum(A0 * B0)
            t2 = (np.sum(A0) * np.sum(B0)) / ((n - 1) * (n - 2))
            t3 = (2.0 / (n - 2)) * np.sum(A0.sum(axis=1) * B0.sum(axis=1))
            return float((t1 + t2 - t3) / (n * (n - 3)))

        u_kl = _hsic_u(K, L)
        u_kk = _hsic_u(K, K)
        u_ll = _hsic_u(L, L)
        cka_unb = u_kl / np.sqrt(max(u_kk * u_ll, 1e-30)) if (u_kk > 0 and u_ll > 0) else float('nan')
    else:
        cka_unb = float('nan')
    return float(cka_std), float(cka_unb)


def compute_geometry_metrics(Z: np.ndarray) -> tuple[dict, np.ndarray]:
    """Compute effective rank, isotropy, and L2 norm distribution metrics for Z [N, M].
    Also returns the centered Gram matrix K_c = Z_c @ Z_c^T ([N, N], float32) for CKA.
    """
    Z64 = Z.astype(np.float64, copy=False)
    N, M = Z64.shape
    eps = 1e-12

    # 1. L2 norm distribution (raw embeddings)
    norms = np.linalg.norm(Z64, axis=1)
    norm_mean = float(np.mean(norms))
    norm_std = float(np.std(norms, ddof=1)) if N > 1 else 0.0
    norm_cv = float(norm_std / max(norm_mean, eps))
    p05, p50, p95 = np.percentile(norms, [5, 50, 95])
    mean_vec = Z64.mean(axis=0)
    mean_vec_norm = float(np.linalg.norm(mean_vec))
    dc_norm_ratio = float(mean_vec_norm / max(norm_mean, eps))

    # 2. Raw pairwise cosine similarity (Ethayarajh 2019 anisotropy)
    Z_unit = Z64 / np.maximum(norms[:, None], eps)
    C_raw = Z_unit @ Z_unit.T
    off_mask = ~np.eye(N, dtype=bool)
    off_raw = C_raw[off_mask]
    mean_cos_raw = float(np.mean(off_raw))
    std_cos_raw = float(np.std(off_raw))
    isotropy_raw = float(1.0 - mean_cos_raw)

    # 3. Centered embeddings, centered Gram, singular values, effective rank, PR
    Zc = Z64 - mean_vec[None, :]
    K_c = Zc @ Zc.T
    eigvals = np.linalg.eigvalsh(K_c)
    eigvals = np.maximum(eigvals, 0.0)[::-1]  # descending
    # Keep up to min(N-1, M) non-trivial eigenvalues
    max_rank = max(1, min(N - 1, M))
    lam = eigvals[:max_rank]
    svals = np.sqrt(lam)
    sv_sum = float(np.sum(svals))
    lam_sum = float(np.sum(lam))

    if sv_sum > eps:
        p_sv = svals / sv_sum
        p_pos = p_sv[p_sv > 1e-15]
        sv_entropy = float(-np.sum(p_pos * np.log(p_pos)))
        erank = float(np.exp(sv_entropy))
    else:
        sv_entropy, erank = 0.0, 0.0

    erank_norm = float(erank / max_rank)

    if lam_sum > eps:
        pr = float((lam_sum ** 2) / max(float(np.sum(lam ** 2)), eps))
        top1_var = float(lam[0] / lam_sum)
        top5_var = float(np.sum(lam[:min(5, len(lam))]) / lam_sum)
        top10_var = float(np.sum(lam[:min(10, len(lam))]) / lam_sum)
    else:
        pr, top1_var, top5_var, top10_var = 0.0, float('nan'), float('nan'), float('nan')

    # 4. Centered pairwise cosine similarity
    c_norms = np.linalg.norm(Zc, axis=1)
    Zc_unit = Zc / np.maximum(c_norms[:, None], eps)
    C_cen = Zc_unit @ Zc_unit.T
    off_cen = C_cen[off_mask]
    mean_cos_cen = float(np.mean(off_cen))
    std_cos_cen = float(np.std(off_cen))

    # 5. Mu & Viswanath (2018) partition-function isotropy on unit-normalized raw embeddings
    # Approximate directions using top/bottom singular vectors of Z_unit (exact for M <= N, tight bound otherwise)
    # Use eigendecomposition of Z_unit @ Z_unit^T to get right singular vectors v_k = Z_unit^T u_k / s_k
    e_u, U = np.linalg.eigh(C_raw)
    keep = e_u > 1e-8
    if np.sum(keep) >= 2:
        # Projections of all samples onto each non-zero right singular vector:
        # Z_unit @ v_k = sqrt(e_k) * u_k
        e_pos = e_u[keep]
        U_pos = U[:, keep]
        proj = U_pos * np.sqrt(e_pos)[None, :]  # [N, r]
        # Partition function Z(c) = sum_i exp(c^T z_i) over unit vectors c = ±v_k
        log_z_pos = np.log(np.sum(np.exp(np.clip(proj, -50, 50)), axis=0))
        log_z_neg = np.log(np.sum(np.exp(np.clip(-proj, -50, 50)), axis=0))
        all_log_z = np.concatenate([log_z_pos, log_z_neg])
        iso_partition = float(np.exp(np.min(all_log_z) - np.max(all_log_z)))
    else:
        iso_partition = 0.0

    metrics = {
        'n_samples': int(N),
        'feat_dim': int(M),
        'erank': erank,
        'erank_norm': erank_norm,
        'sv_entropy': sv_entropy,
        'participation_ratio': pr,
        'top1_var_ratio': top1_var,
        'top5_var_ratio': top5_var,
        'top10_var_ratio': top10_var,
        'mean_pairwise_cos_raw': mean_cos_raw,
        'std_pairwise_cos_raw': std_cos_raw,
        'isotropy_raw': isotropy_raw,
        'mean_pairwise_cos_centered': mean_cos_cen,
        'std_pairwise_cos_centered': std_cos_cen,
        'isotropy_partition': iso_partition,
        'l2_norm_mean': norm_mean,
        'l2_norm_std': norm_std,
        'l2_norm_cv': norm_cv,
        'l2_norm_median': float(p50),
        'l2_norm_p05': float(p05),
        'l2_norm_p95': float(p95),
        'l2_norm_p95_p05_ratio': float(p95 / max(p05, eps)),
        'mean_vec_norm': mean_vec_norm,
        'dc_norm_ratio': dc_norm_ratio,
    }
    return metrics, K_c.astype(np.float32)


def compute_sample_drift(Z0: np.ndarray, Zt: np.ndarray) -> dict:
    """Sample-wise cosine similarity & relative L2 shift between Zt and Z0 ([N, M])."""
    A = Z0.astype(np.float64, copy=False)
    B = Zt.astype(np.float64, copy=False)
    eps = 1e-12
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    cos = np.sum(A * B, axis=1) / np.maximum(na * nb, eps)
    rel_l2 = float(np.linalg.norm(B - A) / max(np.linalg.norm(A), eps))
    # Centered sample cosine similarity
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    cos_c = np.sum(Ac * Bc, axis=1) / np.maximum(np.linalg.norm(Ac, axis=1) * np.linalg.norm(Bc, axis=1), eps)
    return {
        'cos_sim_vs_0_mean': float(np.mean(cos)),
        'cos_sim_vs_0_std': float(np.std(cos, ddof=1)),
        'cos_sim_vs_0_centered_mean': float(np.mean(cos_c)),
        'rel_l2_shift_vs_0': rel_l2,
    }


def compute_patch_diversity(H_patches: np.ndarray) -> dict:
    """Measure within-window patch collapse/diversity on H_patches [N_seq, P, D]."""
    H = H_patches.astype(np.float64, copy=False)
    N_seq, P, D = H.shape
    eps = 1e-12

    # Per-window mean pairwise cosine similarity across P patches
    norms = np.linalg.norm(H, axis=2, keepdims=True)  # [N_seq, P, 1]
    Hu = H / np.maximum(norms, eps)
    # [N_seq, P, P] -> average off-diagonal
    sum_all = np.sum(Hu, axis=1)  # [N_seq, D]
    # sum_{p!=q} cos(p, q) = ||sum_p u_p||^2 - P
    pair_mean = (np.sum(sum_all ** 2, axis=1) - P) / max(P * (P - 1), 1)

    # Variance decomposition: total variance vs within-window (across patches) variance
    win_means = H.mean(axis=1, keepdims=True)  # [N_seq, 1, D]
    within_var = float(np.mean((H - win_means) ** 2))
    total_var = float(np.mean((H - H.mean(axis=(0, 1), keepdims=True)) ** 2))
    within_var_frac = float(within_var / max(total_var, eps))

    # Patch token L2 norm stats
    pnorms = norms.reshape(-1)
    return {
        'within_win_patch_cos_mean': float(np.mean(pair_mean)),
        'within_win_patch_cos_std': float(np.std(pair_mean, ddof=1)),
        'within_win_var_frac': within_var_frac,
        'patch_token_norm_mean': float(np.mean(pnorms)),
        'patch_token_norm_cv': float(np.std(pnorms) / max(np.mean(pnorms), eps)),
    }


# ── Deterministic Test Subset Loaders (Exact Parity with eval_large_ckpt_fast) ─

def _stratified_or_spaced_indices(n: int, labels, max_samples: int, seed: int = 42) -> np.ndarray:
    if n <= max_samples:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    if labels is not None:
        labels = np.asarray(labels)
        classes = np.unique(labels)
        per_cls = max(1, max_samples // len(classes))
        chosen = []
        for c in classes:
            idx = np.where(labels == c)[0]
            chosen.append(rng.choice(idx, size=min(len(idx), per_cls), replace=False))
        idx = np.sort(np.concatenate(chosen))
        if len(idx) < max_samples:
            rem = np.setdiff1d(np.arange(n), idx)
            extra = rng.choice(rem, size=min(len(rem), max_samples - len(idx)), replace=False)
            idx = np.sort(np.concatenate([idx, extra]))
        return idx[:max_samples]
    return np.linspace(0, n - 1, max_samples, dtype=int)


def build_target_gram(Y: np.ndarray, kind: str, num_classes: int | None = None) -> np.ndarray:
    if kind == 'classification':
        y_int = Y.astype(int).reshape(-1)
        n_cls = int(num_classes) if num_classes is not None else int(y_int.max() + 1)
        oh = np.zeros((len(y_int), n_cls), dtype=np.float64)
        oh[np.arange(len(y_int)), y_int] = 1.0
        oh -= oh.mean(axis=0, keepdims=True)
        return (oh @ oh.T).astype(np.float32)
    Y2 = Y.reshape(len(Y), -1).astype(np.float64)
    Y2 -= Y2.mean(axis=0, keepdims=True)
    return (Y2 @ Y2.T).astype(np.float32)


def prepare_6_test_subsets(max_samples: int = 512, seed: int = 42) -> dict:
    """Prepare fixed deterministic test subsets for all 6 canonical tasks."""
    p = VE.load_protocol('large')
    bundles = {}

    # 1-4. Table-7 tasks (tep, hydraulic_system, samyang, coal_fired_boiler)
    for task in ('tep', 'hydraulic_system', 'samyang', 'coal_fired_boiler'):
        for subtask, ds_dict, meta, kind in R.prepare_task(task, p):
            ds_test = ds_dict['test']
            labels = None
            if kind == 'classification':
                if hasattr(ds_test, '_labels'):
                    labels = np.asarray(ds_test._labels)
                else:
                    labels = np.array([int(ds_test[i][1]) for i in range(len(ds_test))])
            idx = _stratified_or_spaced_indices(len(ds_test), labels, max_samples=max_samples, seed=seed)
            xs, ys, masks = [], [], []
            for i in idx:
                x, y, m = ds_test[int(i)]
                xs.append(np.asarray(x, dtype=np.float32))
                ys.append(np.asarray(y))
                masks.append(np.asarray(m, dtype=np.int64))
            X = np.stack(xs, axis=0)      # [N, C, L]
            Y = np.stack(ys, axis=0)
            M = np.stack(masks, axis=0)   # [N, L]
            if X.shape[-1] % 8:
                pad = 512 - X.shape[-1]
                X = np.pad(X, ((0, 0), (0, 0), (pad, 0)), mode='constant')
                M = np.pad(M, ((0, 0), (pad, 0)), mode='constant')
            n_cls = int(meta['num_classes']) if kind == 'classification' else None
            bundles[subtask] = {
                'type': 'table7',
                'kind': kind,
                'X': X,
                'M': M,
                'Y': Y,
                'K_Y': build_target_gram(Y, kind, n_cls),
            }
            print(f'  [test subset] {subtask:18s} ({kind:14s}): X={X.shape}', flush=True)

    # 5. Turning Chatter (Q2 windows.npy [2124, 8, 512], 3 classes)
    tc_dir = PRJ / 'turning_chatter_eval'
    U = pd.read_csv(tc_dir / 'data/units.csv')
    W_tc = np.load(tc_dir / 'data/windows.npy')  # [2124, 8, 512]
    y_tc = U.y.to_numpy()
    idx_tc = _stratified_or_spaced_indices(len(W_tc), y_tc, max_samples=max_samples, seed=seed)
    bundles['turning_chatter'] = {
        'type': 'turning_chatter',
        'kind': 'classification',
        'W': W_tc[idx_tc].astype(np.float32),  # [N, 8, 512]
        'Y': y_tc[idx_tc],
        'K_Y': build_target_gram(y_tc[idx_tc], 'classification', 3),
    }
    print(f'  [test subset] {"turning_chatter":18s} (classification): W={bundles["turning_chatter"]["W"].shape}', flush=True)

    # 6. McMaster Battery (LOCO test normalization per cell, [N, 512] for V & I)
    mc_dir = PRJ / 'final_encoder_evaluation/task_data/mcmaster'
    W_mc = pd.read_csv(mc_dir / 'units.csv')
    tj = json.loads((mc_dir / 'task.json').read_text())
    Xv_raw = np.load(tj['Xv'])
    Xi_raw = np.load(tj['Xi'])
    # For each sample, apply the exact test-fold LOCO z-score using the cell where it is 'test'
    Xv_norm = np.empty_like(Xv_raw, dtype=np.float32)
    Xi_norm = np.empty_like(Xi_raw, dtype=np.float32)
    for cell in ['m1000', 'm448-N', 'm80']:
        fit = (W_mc[f'part_fold_{cell}'] == 'fit').to_numpy()
        tst = (W_mc[f'part_fold_{cell}'] == 'test').to_numpy()
        Xv_norm[tst] = ((Xv_raw[tst] - float(Xv_raw[fit].mean())) / float(Xv_raw[fit].std())).astype(np.float32)
        Xi_norm[tst] = ((Xi_raw[tst] - float(Xi_raw[fit].mean())) / float(Xi_raw[fit].std())).astype(np.float32)
    y_mc = W_mc['soc_pct'].to_numpy(dtype=np.float64)
    # Stratify evenly across the 3 cells
    cell_ids = W_mc['cell_id'].to_numpy()
    idx_mc = _stratified_or_spaced_indices(len(W_mc), cell_ids, max_samples=max_samples, seed=seed)
    bundles['mcmaster'] = {
        'type': 'mcmaster',
        'kind': 'regression',
        'Xv': Xv_norm[idx_mc],
        'Xi': Xi_norm[idx_mc],
        'Y': y_mc[idx_mc],
        'K_Y': build_target_gram(y_mc[idx_mc], 'regression'),
    }
    print(f'  [test subset] {"mcmaster":18s} (regression    ): Xv={bundles["mcmaster"]["Xv"].shape}, Xi={bundles["mcmaster"]["Xi"].shape}', flush=True)

    return bundles


# ── Frozen Encoder Forward (Exact Parity + Multi-Layer Hidden States) ────────

def load_encoder_fast(size: str, checkpoint: str):
    p = VE.load_protocol(size)
    model = R.load_encoder(p, checkpoint)
    patch_t5_fast(model.encoder)
    model.eval().requires_grad_(False)
    return model


@torch.inference_mode()
def forward_hidden_states(model, x_np: np.ndarray, m_np: np.ndarray, kind: str, block_indices: list[int], bs: int = 128):
    """Run frozen MOMENT encoder on [N, C, 512] and return:
      - final_h: [N, C, P, D] float32 (exact last_hidden_state after final_layer_norm)
      - layer_pooled: dict[layer_name -> [N, C, D] float32] (patch-mean per selected layer)
    """
    N, C, L = x_np.shape
    eff_bs = max(16, min(bs, 2048 // max(1, C)))
    final_chunks = []
    layer_chunks = {}

    for i in range(0, N, eff_bs):
        x = torch.from_numpy(np.ascontiguousarray(x_np[i:i + eff_bs])).cuda().float()
        mask = torch.from_numpy(np.ascontiguousarray(m_np[i:i + eff_bs])).cuda().long()
        b = x.shape[0]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            xn = model.normalizer(x=x, mask=mask, mode='norm')
            xn = torch.nan_to_num(xn, nan=0.0, posinf=0.0, neginf=0.0)
            xt = model.tokenizer(x=xn)
            embed_mask = torch.ones_like(mask) if kind == 'forecasting' else mask
            enc_in = model.patch_embedding(xt, mask=embed_mask)  # [b, C, P, D]
            P = enc_in.shape[2]
            D = enc_in.shape[3]
            enc_in_flat = enc_in.reshape(b * C, P, D)
            patch_mask = Masking.convert_seq_to_patch_view(mask, model.patch_len)
            attn_mask = patch_mask.repeat_interleave(C, dim=0)
            out = model.encoder(
                inputs_embeds=enc_in_flat,
                attention_mask=attn_mask,
                output_hidden_states=True,
            )

        h_fin = out.last_hidden_state.float().reshape(b, C, P, D)
        final_chunks.append(h_fin.cpu().numpy().astype(np.float32))

        selected = [('patch_emb', out.hidden_states[0])]
        for bi in block_indices:
            if bi < len(model.encoder.block):
                selected.append((f'block_{bi}', out.hidden_states[bi + 1]))
        selected.append(('final_out', out.last_hidden_state))

        for lname, ht in selected:
            hp = ht.float().reshape(b, C, P, D).mean(dim=2).cpu().numpy().astype(np.float32)  # [b, C, D]
            layer_chunks.setdefault(lname, []).append(hp)

    final_h = np.concatenate(final_chunks, axis=0)
    layer_pooled = {ln: np.concatenate(ch, axis=0) for ln, ch in layer_chunks.items()}
    return final_h, layer_pooled


def extract_task_views(model, bundle: dict, block_indices: list[int]):
    """Return:
      - head_feat: [N, M] exact downstream probe representation
      - enc_d:     [N_seq, D] native D-dim patch-averaged encoder embedding (up to 1024 seqs)
      - patch_h:   [N_seq_p, P, D] patch-level tensor (up to 512 seqs) for patch diversity
      - layer_feats: dict[layer_name -> [N, M_layer]] for layer-wise CKA & geometry
    """
    btype = bundle['type']
    kind = bundle['kind']

    if btype == 'table7':
        final_h, layer_p = forward_hidden_states(model, bundle['X'], bundle['M'], kind, block_indices)
        N, C, P, D = final_h.shape
        if kind == 'classification':
            # Exact eval_large_ckpt_fast: enc.mean(dim=2).permute(0,2,1).flatten(1)
            head_feat = final_h.mean(axis=2).transpose(0, 2, 1).reshape(N, C * D)
        else:
            # Exact eval_large_ckpt_fast: enc.flatten(2) -> [N, C, P*D] -> squeeze C=1 -> [N, P*D]
            head_feat = final_h.reshape(N, C * P * D)

        # Native D-dim patch-averaged embeddings across channel-windows
        all_d = final_h.mean(axis=2).reshape(N * C, D)
        if len(all_d) > 1024:
            sel = np.linspace(0, len(all_d) - 1, 1024, dtype=int)
            enc_d = all_d[sel]
        else:
            enc_d = all_d

        all_p = final_h.reshape(N * C, P, D)
        if len(all_p) > 512:
            selp = np.linspace(0, len(all_p) - 1, 512, dtype=int)
            patch_h = all_p[selp]
        else:
            patch_h = all_p

        layer_feats = {ln: arr.reshape(N, C * D) for ln, arr in layer_p.items()}
        layer_enc_d = {
            ln: (arr.reshape(N * C, D)[np.linspace(0, N * C - 1, 1024, dtype=int)] if N * C > 1024 else arr.reshape(N * C, D))
            for ln, arr in layer_p.items()
        }
        return head_feat, enc_d, patch_h, layer_feats, layer_enc_d

    elif btype == 'turning_chatter':
        W = bundle['W']  # [N, K=8, 512]
        N, K, L = W.shape
        flat = W.reshape(N * K, 1, L)
        M = np.ones((N * K, L), dtype=np.int64)
        final_h, layer_p = forward_hidden_states(model, flat, M, 'classification', block_indices)
        _, _, P, D = final_h.shape
        # Exact eval_large_ckpt_fast: mean over patches P, then mean over K=8 sub-windows
        sub_d = final_h.mean(axis=2).reshape(N, K, D)
        head_feat = sub_d.mean(axis=1)  # [N, D]
        enc_d = head_feat
        patch_h = final_h.reshape(N * K, P, D)[np.linspace(0, N * K - 1, min(512, N * K), dtype=int)]
        layer_feats = {ln: arr.reshape(N, K, D).mean(axis=1) for ln, arr in layer_p.items()}
        layer_enc_d = layer_feats
        return head_feat, enc_d, patch_h, layer_feats, layer_enc_d

    elif btype == 'mcmaster':
        Xv = bundle['Xv'][:, None, :]  # [N, 1, 512]
        Xi = bundle['Xi'][:, None, :]
        N, _, L = Xv.shape
        M = np.ones((N, L), dtype=np.int64)
        fv, lpv = forward_hidden_states(model, Xv, M, 'classification', block_indices)
        fi, lpi = forward_hidden_states(model, Xi, M, 'classification', block_indices)
        _, _, P, D = fv.shape
        ev = fv.mean(axis=2).reshape(N, D)
        ei = fi.mean(axis=2).reshape(N, D)
        head_feat = np.concatenate([ev, ei], axis=1)  # [N, 2*D]
        enc_d = np.concatenate([ev, ei], axis=0)      # [2*N, D]
        if len(enc_d) > 1024:
            enc_d = enc_d[np.linspace(0, len(enc_d) - 1, 1024, dtype=int)]
        patch_all = np.concatenate([fv.reshape(N, P, D), fi.reshape(N, P, D)], axis=0)
        patch_h = patch_all[np.linspace(0, len(patch_all) - 1, min(512, len(patch_all)), dtype=int)]
        layer_feats = {
            ln: np.concatenate([lpv[ln].reshape(N, D), lpi[ln].reshape(N, D)], axis=1)
            for ln in lpv
        }
        layer_enc_d = {
            ln: np.concatenate([lpv[ln].reshape(N, D), lpi[ln].reshape(N, D)], axis=0)[:1024]
            for ln in lpv
        }
        return head_feat, enc_d, patch_h, layer_feats, layer_enc_d

    raise ValueError(btype)


# ── Layer-wise Weight Distances ──────────────────────────────────────────────

def _param_groups(keys):
    groups = {}
    block_re = re.compile(r'^encoder\.block\.(\d+)\.')
    for k in keys:
        if k.endswith('.pe') or 'embed_tokens' in k:
            continue
        if k.startswith('head.'):
            groups.setdefault('head', []).append(k)
            continue
        groups.setdefault('encoder_all', []).append(k)
        if k == 'patch_embedding.mask_embedding':
            groups.setdefault('patch_mask_embedding', []).append(k)
        elif k.startswith('patch_embedding.value_embedding'):
            groups.setdefault('patch_value_embedding', []).append(k)
        elif k.startswith('encoder.final_layer_norm'):
            groups.setdefault('final_layer_norm', []).append(k)
        else:
            m = block_re.match(k)
            if m:
                bi = int(m.group(1))
                groups.setdefault(f'block_{bi}', []).append(k)
                if 'SelfAttention' in k:
                    groups.setdefault('all_attn', []).append(k)
                elif 'DenseReluDense' in k:
                    groups.setdefault('all_ffn', []).append(k)
                elif 'layer_norm' in k:
                    groups.setdefault('all_ln', []).append(k)
    return groups


def compute_weight_distances(entries: list, out_dir: Path, mirror_dir: Path | None, seed: int):
    print('\n>>> Computing layer-wise weight distances vs Step 0...', flush=True)
    sd0 = torch.load(entries[0][3], map_location='cpu', weights_only=False)['model_state_dict']
    groups = _param_groups(list(sd0.keys()))
    rows = []
    for label, phase, step, ckpt_path in entries:
        sdt = sd0 if step == 0 else torch.load(ckpt_path, map_location='cpu', weights_only=False)['model_state_dict']
        for gname, gkeys in sorted(groups.items()):
            diff_sq = norm0_sq = normt_sq = dot = 0.0
            n_p = 0
            for k in gkeys:
                a = sd0[k].float().reshape(-1)
                b = sdt[k].float().reshape(-1)
                d = b - a
                diff_sq += float(torch.dot(d, d).item())
                norm0_sq += float(torch.dot(a, a).item())
                normt_sq += float(torch.dot(b, b).item())
                dot += float(torch.dot(a, b).item())
                n_p += a.numel()
            n0 = np.sqrt(norm0_sq)
            nt = np.sqrt(normt_sq)
            al2 = np.sqrt(diff_sq)
            rl2 = al2 / n0 if n0 > 0 else float('nan')
            cs = dot / (n0 * nt) if (n0 > 0 and nt > 0) else float('nan')
            rows.append({
                'label': label, 'train_seed': seed, 'phase': phase, 'step': step,
                'group': gname, 'n_params': n_p,
                'abs_l2': float(al2), 'rel_l2': float(rl2),
                'cos_sim': float(cs), 'cos_dist': float(1.0 - cs),
            })
        enc_r = [r for r in rows if r['label'] == label and r['group'] == 'encoder_all'][0]
        print(f"  [weights] step={step:4d} ({phase:13s}): encoder_all rel_l2={enc_r['rel_l2']:.4f}, cos_dist={enc_r['cos_dist']:.5f}", flush=True)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    f_out = out_dir / f'early_0_2k_s{seed}_weight_distances.csv'
    df.to_csv(f_out, index=False)
    if mirror_dir is not None and mirror_dir.resolve() != out_dir.resolve():
        mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f_out, mirror_dir / f_out.name)
    print(f'>>> Saved {f_out} ({len(df)} rows)', flush=True)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', default='3e-4')
    ap.add_argument('--steps', type=int, nargs='+', default=DEFAULT_STEPS)
    ap.add_argument('--include-decayed', action='store_true', default=True)
    ap.add_argument('--max-samples', type=int, default=512)
    ap.add_argument('--out-dir', default=str(HERE / 'results/rq1_large/early_0_2k'))
    ap.add_argument('--mirror-dir', default='/mnt/workspace/jaechan_lee/cpt_vs_scratch/results/rq1_large/early_0_2k')
    ap.add_argument('--skip-weights', action='store_true', default=False)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir)
    mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None
    prefix = f'large_cpt_lr{args.lr}_early_0_2k_s{args.seed}'

    models_dir = run_dir / 'models'
    entries = []
    for s in sorted(set(args.steps)):
        p = models_dir / f'model_step{s:06d}.pth'
        if p.exists():
            entries.append((f'{prefix}_step{s}', 'stable', s, p))
    if args.include_decayed:
        pd_ckpt = models_dir / 'model_N002000_decayed.pth'
        if pd_ckpt.exists():
            entries.append((f'{prefix}_N2000_decayed', 'decay_N002000', 2000, pd_ckpt))
    if not entries:
        raise FileNotFoundError(f'No checkpoints in {models_dir}')

    if not args.skip_weights:
        compute_weight_distances(entries, out_dir, mirror_dir, args.seed)

    print(f'\n>>> Preparing 6 downstream test subsets (max_samples={args.max_samples})...', flush=True)
    bundles = prepare_6_test_subsets(max_samples=args.max_samples, seed=42)

    # First evaluate Public MOMENT-1-Small (step 0 reference) for direct comparison!
    print('\n>>> Extracting reference geometry for Public MOMENT-1-Small (step 0)...', flush=True)
    small_rows = []
    small_layer_rows = []
    m_small = load_encoder_fast('small', 'vanilla')
    for task in TASKS_6:
        bundle = bundles[task]
        hf, ed, ph, lfeats, lenc_d = extract_task_views(m_small, bundle, SELECTED_SMALL_BLOCKS)
        pdiv = compute_patch_diversity(ph)
        for view_name, Z in (('head_feat', hf), ('enc_d', ed)):
            gm, K_c = compute_geometry_metrics(Z)
            if view_name == 'head_feat':
                l_std, l_unb = linear_cka_from_grams(K_c, bundle['K_Y'])
            else:
                l_std, l_unb = float('nan'), float('nan')
            small_rows.append({
                'model': 'public_small', 'label': 'public_small_step0',
                'train_seed': -1, 'phase': 'vanilla', 'step': 0,
                'task': task, 'view': view_name,
                **gm, **pdiv,
                'cka_vs_0_linear': float('nan'), 'cka_vs_0_debiased': float('nan'),
                'cka_vs_2000_debiased': float('nan'),
                'label_cka_linear': l_std, 'label_cka_debiased': l_unb,
                'cos_sim_vs_0_mean': float('nan'), 'cos_sim_vs_0_std': float('nan'),
                'cos_sim_vs_0_centered_mean': float('nan'), 'rel_l2_shift_vs_0': float('nan'),
            })
        for lname in lfeats:
            gm_l, K_l = compute_geometry_metrics(lenc_d[lname])
            _, l_unb_l = linear_cka_from_grams(
                (lfeats[lname].astype(np.float64) - lfeats[lname].mean(0)) @ (lfeats[lname].astype(np.float64) - lfeats[lname].mean(0)).T,
                bundle['K_Y'],
            )
            small_layer_rows.append({
                'model': 'public_small', 'label': 'public_small_step0',
                'train_seed': -1, 'phase': 'vanilla', 'step': 0,
                'task': task, 'layer': lname,
                'erank': gm_l['erank'], 'erank_norm': gm_l['erank_norm'],
                'mean_pairwise_cos_raw': gm_l['mean_pairwise_cos_raw'],
                'isotropy_raw': gm_l['isotropy_raw'],
                'l2_norm_mean': gm_l['l2_norm_mean'], 'l2_norm_cv': gm_l['l2_norm_cv'],
                'dc_norm_ratio': gm_l['dc_norm_ratio'],
                'cka_vs_0_linear': float('nan'), 'cka_vs_0_debiased': float('nan'),
                'label_cka_debiased': l_unb_l,
            })
    del m_small
    gc.collect(); torch.cuda.empty_cache()

    # Now evaluate all Large checkpoints in order (Step 0 first so we cache Step 0 anchors!)
    print(f'\n>>> Extracting representations for {len(entries)} Large checkpoints (s{args.seed})...', flush=True)
    ref0_head = {}
    ref0_enc_d = {}
    ref0_grams_head = {}
    ref0_grams_enc_d = {}
    ref0_layer_grams = {}

    # Also cache all final head_feat Grams so we can compute dual-anchor CKA vs Step 2000 (stable)!
    all_grams_head = {}
    all_grams_enc_d = {}

    main_rows = list(small_rows)
    layer_rows = list(small_layer_rows)

    for label, phase, step, ckpt_path in entries:
        t0 = time.time()
        model = load_encoder_fast('large', str(ckpt_path))
        all_grams_head[label] = {}
        all_grams_enc_d[label] = {}

        for task in TASKS_6:
            bundle = bundles[task]
            hf, ed, ph, lfeats, lenc_d = extract_task_views(model, bundle, SELECTED_LARGE_BLOCKS)
            pdiv = compute_patch_diversity(ph)

            gm_h, K_h = compute_geometry_metrics(hf)
            gm_d, K_d = compute_geometry_metrics(ed)
            all_grams_head[label][task] = K_h
            all_grams_enc_d[label][task] = K_d

            if step == 0 and phase == 'stable':
                ref0_head[task] = hf.astype(np.float32)
                ref0_enc_d[task] = ed.astype(np.float32)
                ref0_grams_head[task] = K_h
                ref0_grams_enc_d[task] = K_d
                ref0_layer_grams[task] = {}

            l_std, l_unb = linear_cka_from_grams(K_h, bundle['K_Y'])

            for view_name, Z, gm, K_cur, Z0, K0 in (
                ('head_feat', hf, gm_h, K_h, ref0_head[task], ref0_grams_head[task]),
                ('enc_d',     ed, gm_d, K_d, ref0_enc_d[task], ref0_grams_enc_d[task]),
            ):
                if step == 0 and phase == 'stable':
                    cka_l, cka_u = 1.0, 1.0
                    drift = {
                        'cos_sim_vs_0_mean': 1.0, 'cos_sim_vs_0_std': 0.0,
                        'cos_sim_vs_0_centered_mean': 1.0, 'rel_l2_shift_vs_0': 0.0,
                    }
                else:
                    cka_l, cka_u = linear_cka_from_grams(K0, K_cur)
                    drift = compute_sample_drift(Z0, Z)

                main_rows.append({
                    'model': 'large_cpt', 'label': label,
                    'train_seed': args.seed, 'phase': phase, 'step': step,
                    'task': task, 'view': view_name,
                    **gm, **pdiv,
                    'cka_vs_0_linear': cka_l, 'cka_vs_0_debiased': cka_u,
                    'cka_vs_2000_debiased': float('nan'),  # filled below
                    'label_cka_linear': l_std if view_name == 'head_feat' else float('nan'),
                    'label_cka_debiased': l_unb if view_name == 'head_feat' else float('nan'),
                    **drift,
                })

            # Layer-wise depth profile
            for lname in lfeats:
                gm_l, _ = compute_geometry_metrics(lenc_d[lname])
                Zf = lfeats[lname].astype(np.float64)
                Zf -= Zf.mean(axis=0, keepdims=True)
                K_lf = (Zf @ Zf.T).astype(np.float32)
                if step == 0 and phase == 'stable':
                    ref0_layer_grams[task][lname] = K_lf
                    cl_l, cl_u = 1.0, 1.0
                else:
                    cl_l, cl_u = linear_cka_from_grams(ref0_layer_grams[task][lname], K_lf)
                _, lbl_u = linear_cka_from_grams(K_lf, bundle['K_Y'])
                layer_rows.append({
                    'model': 'large_cpt', 'label': label,
                    'train_seed': args.seed, 'phase': phase, 'step': step,
                    'task': task, 'layer': lname,
                    'erank': gm_l['erank'], 'erank_norm': gm_l['erank_norm'],
                    'mean_pairwise_cos_raw': gm_l['mean_pairwise_cos_raw'],
                    'isotropy_raw': gm_l['isotropy_raw'],
                    'l2_norm_mean': gm_l['l2_norm_mean'], 'l2_norm_cv': gm_l['l2_norm_cv'],
                    'dc_norm_ratio': gm_l['dc_norm_ratio'],
                    'cka_vs_0_linear': cl_l, 'cka_vs_0_debiased': cl_u,
                    'label_cka_debiased': lbl_u,
                })

        del model
        gc.collect(); torch.cuda.empty_cache()

        # Quick progress print (mean across 6 tasks on enc_d)
        sub_d = [r for r in main_rows if r['label'] == label and r['view'] == 'enc_d']
        sub_h = [r for r in main_rows if r['label'] == label and r['view'] == 'head_feat']
        print(
            f"  [repr] step={step:4d} ({phase:13s}) ({time.time() - t0:4.1f}s) | "
            f"head CKA0={np.mean([r['cka_vs_0_debiased'] for r in sub_h]):.3f} "
            f"cos0={np.mean([r['cos_sim_vs_0_mean'] for r in sub_h]):.3f} | "
            f"enc_d erank={np.mean([r['erank'] for r in sub_d]):5.1f} "
            f"cos_raw={np.mean([r['mean_pairwise_cos_raw'] for r in sub_d]):.3f} "
            f"dc_ratio={np.mean([r['dc_norm_ratio'] for r in sub_d]):.3f} "
            f"patch_cos={np.mean([r['within_win_patch_cos_mean'] for r in sub_d]):.3f} "
            f"norm={np.mean([r['l2_norm_mean'] for r in sub_d]):5.2f} "
            f"lblCKA={np.mean([r['label_cka_debiased'] for r in sub_h]):.3f}",
            flush=True,
        )

    # Fill dual-anchor CKA vs Step 2000 (stable)
    anchor2k = f'{prefix}_step2000'
    if anchor2k in all_grams_head:
        for r in main_rows:
            if r['model'] != 'large_cpt':
                continue
            lb, tsk, vw = r['label'], r['task'], r['view']
            K_cur = all_grams_head[lb][tsk] if vw == 'head_feat' else all_grams_enc_d[lb][tsk]
            K_2k = all_grams_head[anchor2k][tsk] if vw == 'head_feat' else all_grams_enc_d[anchor2k][tsk]
            _, c2k = linear_cka_from_grams(K_2k, K_cur)
            r['cka_vs_2000_debiased'] = c2k

    out_dir.mkdir(parents=True, exist_ok=True)
    df_main = pd.DataFrame(main_rows)
    df_layer = pd.DataFrame(layer_rows)
    f_main = out_dir / f'early_0_2k_s{args.seed}_repr_metrics.csv'
    f_layer = out_dir / f'early_0_2k_s{args.seed}_repr_layerwise.csv'
    df_main.to_csv(f_main, index=False)
    df_layer.to_csv(f_layer, index=False)

    if mirror_dir is not None and mirror_dir.resolve() != out_dir.resolve():
        mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f_main, mirror_dir / f_main.name)
        shutil.copy2(f_layer, mirror_dir / f_layer.name)

    # Print Public Small reference line for immediate insight
    sm_d = df_main[(df_main['model'] == 'public_small') & (df_main['view'] == 'enc_d')]
    sm_h = df_main[(df_main['model'] == 'public_small') & (df_main['view'] == 'head_feat')]
    print(
        f"\n  [REF public_small] enc_d erank={sm_d['erank'].mean():.1f} (norm={sm_d['erank_norm'].mean():.3f}) "
        f"cos_raw={sm_d['mean_pairwise_cos_raw'].mean():.3f} dc_ratio={sm_d['dc_norm_ratio'].mean():.3f} "
        f"patch_cos={sm_d['within_win_patch_cos_mean'].mean():.3f} norm={sm_d['l2_norm_mean'].mean():.2f} "
        f"lblCKA={sm_h['label_cka_debiased'].mean():.3f}",
        flush=True,
    )
    print(f'>>> Saved {f_main} ({len(df_main)} rows) & {f_layer} ({len(df_layer)} rows)', flush=True)


if __name__ == '__main__':
    main()
