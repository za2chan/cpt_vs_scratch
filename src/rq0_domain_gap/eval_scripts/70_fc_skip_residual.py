#!/usr/bin/env python3
"""Test Linear Skip (joint separate-L2) and Residual Forecasting (Ridge & AdamW)
on manufacturing forecasting tasks (samyang, coal_fired_boiler).

Models evaluated:
  - vanilla_large (AutonLab/MOMENT-1-large)
  - v3_large      (final_retrain_v3 large)
  - rho1_small_32k (rho1 >= 0.5 CPT small @ 32K)

For each (task, encoder), compares on identical splits & target space:
  B0. Raw Linear (exact reproduction of 10_mfg_baselines.py)
  B1. Emb Only (Ridge, RevIN-denorm & direct)
  M1. Joint Linear Skip: y_hat = Linear_raw(x_512) + Linear_emb(emb) with separate (alpha_raw, alpha_emb)
  M2a. Residual Forecasting (Ridge): Stage 1 Raw Linear -> Stage 2 Ridge(emb -> residual)
  M2b. Residual Forecasting (AdamW Table-7 head): Stage 1 Raw Linear -> Stage 2 Dropout+Linear(emb -> residual)
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PRJ, RES, HF_REV_LARGE, V3_LARGE, RIDGE_ALPHAS, RidgePath, atomic_json, load_protocol)  # noqa: E402
import run_eval_tuned as R  # noqa: E402
from mfm.models.moment.embedding_cache import _run_frozen_encoder  # noqa: E402
from mfm.runner import set_seed  # noqa: E402

OUT_DIR = RES / "fc_skip_residual"
HF_REV_SMALL = "411e288267f82cce86296dbe4d6c8bc533cc162f"
RHO1_SMALL_32K = str(PRJ / "cpt_vs_scratch/train/runs/rho1_filter/A1_s0_lr1e-3_rho1_ge_0.5/models/model_N032000.pth")

MODELS = [
    ("vanilla_large", "large", HF_REV_LARGE, "vanilla"),
    ("v3_large", "large", HF_REV_LARGE, V3_LARGE),
    ("rho1_small_32k", "small", HF_REV_SMALL, RHO1_SMALL_32K),
]
TASKS = ["samyang", "coal_fired_boiler"]


def stack_fc(ds):
    h = ds.horizon
    X = np.stack([ds.values[t - 512:t] for t in ds.starts]).astype(np.float32)
    Y = np.stack([ds.values[t:t + h] for t in ds.starts]).astype(np.float32)
    return X, Y


@torch.no_grad()
def extract_embeddings(size, hf_rev, ckpt, ds_dict, batch_size=256):
    p = load_protocol()
    p["size"] = size
    p["hf_revision"] = hf_rev
    model = R.load_encoder(p, ckpt)
    out = {}
    for split in ("train", "val", "test"):
        ds = ds_dict[split]
        X_raw, Y = stack_fc(ds)
        n = len(X_raw)
        embs, means, stds = [], [], []
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X_raw[i:i + batch_size]).unsqueeze(1).cuda()
            mb = torch.ones((len(xb), 512), dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc, m, s = _run_frozen_encoder(model, xb, mb, task="forecasting")
            embs.append(enc.float().flatten(2).squeeze(1).cpu().numpy().astype(np.float32))
            means.append(m.float().squeeze(1).cpu().numpy().astype(np.float32))
            stds.append(s.float().squeeze(1).cpu().numpy().astype(np.float32))
        out[split] = {
            "X_raw": X_raw,
            "Y": Y,
            "E": np.concatenate(embs, axis=0),
            "mean": np.concatenate(means, axis=0),
            "std": np.concatenate(stds, axis=0),
        }
    del model
    torch.cuda.empty_cache()
    return out


def mse_np(P, Y):
    return float(np.mean((P.astype(np.float64) - Y.astype(np.float64)) ** 2))


def fit_raw_linear(data, task):
    """Reproduce exact 10_mfg_baselines.py Raw Linear."""
    Xtr, Ytr = data["train"]["X_raw"].astype(np.float64), data["train"]["Y"].astype(np.float64)
    Xva, Yva = data["val"]["X_raw"].astype(np.float64), data["val"]["Y"].astype(np.float64)
    Xte, Yte = data["test"]["X_raw"].astype(np.float64), data["test"]["Y"].astype(np.float64)

    best = None
    for variant in ("plain", "nlinear"):
        if variant == "plain":
            ftr, gtr, fva, fte = Xtr, Ytr, Xva, Xte
            btr = bva = bte = 0.0
        else:
            btr, bva, bte = Xtr[:, -1:], Xva[:, -1:], Xte[:, -1:]
            ftr, gtr, fva, fte = Xtr - btr, Ytr - btr, Xva - bva, Xte - bte
        rp = RidgePath(ftr, gtr)
        for a in RIDGE_ALPHAS:
            pva = rp.predict(fva, a) + bva
            v = mse_np(pva, Yva)
            if best is None or v < best["val_mse"] - 1e-12:
                ptr = rp.predict(ftr, a) + btr
                pte = rp.predict(fte, a) + bte
                best = {
                    "variant": variant, "alpha": float(a),
                    "val_mse": v, "test_mse": mse_np(pte, Yte),
                    "pred_tr": ptr.astype(np.float32),
                    "pred_va": pva.astype(np.float32),
                    "pred_te": pte.astype(np.float32),
                }
    # Verify against stored 10_mfg_baselines.py JSON
    ref = json.loads((RES / f"mfg_baselines/{task}.json").read_text())["raw_linear"]
    assert abs(best["test_mse"] - ref["mse"]) < 1e-5, (best["test_mse"], ref["mse"])
    return best


def zscore_gpu(tr, va, te):
    """Per-column train standardization on GPU (float32)."""
    Xtr = torch.from_numpy(tr).cuda().float()
    Xva = torch.from_numpy(va).cuda().float()
    Xte = torch.from_numpy(te).cuda().float()
    mu = Xtr.mean(0)
    sd = Xtr.std(0, unbiased=False)
    sd[sd < 1e-8] = 1.0
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    Xte = (Xte - mu) / sd
    return Xtr, Xva, Xte


def cg_solve_normal_eq(matvec, rhs, max_iter=150, tol=1e-5):
    """Multi-RHS Conjugate Gradient for SPD system A X = B on GPU (float32)."""
    X = torch.zeros_like(rhs)
    R = rhs.clone()
    P = R.clone()
    rs_old = (R * R).sum(dim=0)
    rhs_norm = torch.sqrt(rs_old).clamp_min(1e-12)
    for it in range(max_iter):
        AP = matvec(P)
        denom = (P * AP).sum(dim=0).clamp_min(1e-30)
        alpha = rs_old / denom
        X = X + P * alpha
        R = R - AP * alpha
        rs_new = (R * R).sum(dim=0)
        rel = (torch.sqrt(rs_new) / rhs_norm).max().item()
        if rel < tol:
            return X, it + 1, rel
        beta = rs_new / rs_old.clamp_min(1e-30)
        P = R + P * beta
        rs_old = rs_new
    return X, max_iter, (torch.sqrt(rs_old) / rhs_norm).max().item()


def solve_single_ridge(Ztr, Zva, Zte, Ytr, Yva, Yte, alphas, denorm_va=None, denorm_te=None, dual_thresh=4096):
    """Exact Ridge for a grid of alphas via Dual Cholesky (if N <= dual_thresh) or Block CG."""
    N, D = Ztr.shape
    ym = Ytr.mean(0, keepdim=True)
    Yc = Ytr - ym
    trials = []
    best = None

    if N <= dual_thresh:
        Ztr64 = Ztr.double()
        Zva64 = Zva.double()
        Zte64 = Zte.double()
        K = Ztr64 @ Ztr64.T
        K = 0.5 * (K + K.T)
        Kva = Zva64 @ Ztr64.T
        Kte = Zte64 @ Ztr64.T
        Yc64 = Yc.double()
        ym64 = ym.double()
        I_N = torch.eye(N, dtype=torch.float64, device=Ztr.device)
        for a in alphas:
            L = torch.linalg.cholesky(K + float(a) * I_N)
            dual_w = torch.cholesky_solve(Yc64, L)
            pva = (Kva @ dual_w + ym64).float()
            pte = (Kte @ dual_w + ym64).float()
            if denorm_va is not None:
                pva = denorm_va(pva)
                pte = denorm_te(pte)
            vm = float(((pva - Yva) ** 2).mean().item())
            tm = float(((pte - Yte) ** 2).mean().item())
            trials.append({"alpha": float(a), "val_mse": vm, "test_mse": tm})
            if best is None or vm < best["val_mse"]:
                best = {"alpha": float(a), "val_mse": vm, "test_mse": tm}
    else:
        rhs = Ztr.T @ Yc
        for a in alphas:
            a_f = float(a)
            def mv(V):
                return Ztr.T @ (Ztr @ V) + a_f * V
            W, iters, rel = cg_solve_normal_eq(mv, rhs, max_iter=150, tol=1e-5)
            pva = Zva @ W + ym
            pte = Zte @ W + ym
            if denorm_va is not None:
                pva = denorm_va(pva)
                pte = denorm_te(pte)
            vm = float(((pva - Yva) ** 2).mean().item())
            tm = float(((pte - Yte) ** 2).mean().item())
            trials.append({"alpha": a_f, "val_mse": vm, "test_mse": tm, "cg_iters": iters, "cg_rel": rel})
            if best is None or vm < best["val_mse"]:
                best = {"alpha": a_f, "val_mse": vm, "test_mse": tm}
    return best, trials


def solve_joint_skip_ridge(Zr_tr, Zr_va, Zr_te, Ze_tr, Ze_va, Ze_te, Ytr, Yva, Yte,
                           alphas_raw, alphas_emb, add_va=0.0, add_te=0.0, dual_thresh=4096):
    """Exact Joint Ridge with separate (alpha_raw, alpha_emb):
       min || Y - (Zr w_r + Ze w_e + b) ||^2 + a_r ||w_r||^2 + a_e ||w_e||^2
    """
    N, Dr = Zr_tr.shape
    De = Ze_tr.shape[1]
    ym = Ytr.mean(0, keepdim=True)
    Yc = Ytr - ym
    trials = []
    best = None

    if N <= dual_thresh:
        Zr64, Zva_r64, Zte_r64 = Zr_tr.double(), Zr_va.double(), Zr_te.double()
        Ze64, Zva_e64, Zte_e64 = Ze_tr.double(), Ze_va.double(), Ze_te.double()
        Kr = Zr64 @ Zr64.T; Kr = 0.5 * (Kr + Kr.T)
        Ke = Ze64 @ Ze64.T; Ke = 0.5 * (Ke + Ke.T)
        Kr_va = Zva_r64 @ Zr64.T
        Ke_va = Zva_e64 @ Ze64.T
        Kr_te = Zte_r64 @ Zr64.T
        Ke_te = Zte_e64 @ Ze64.T
        Yc64 = Yc.double()
        ym64 = ym.double()
        I_N = torch.eye(N, dtype=torch.float64, device=Zr_tr.device)
        for ar in alphas_raw:
            inv_ar = 1.0 / float(ar)
            for ae in alphas_emb:
                inv_ae = 1.0 / float(ae)
                K = inv_ar * Kr + inv_ae * Ke + I_N
                L = torch.linalg.cholesky(K)
                c = torch.cholesky_solve(Yc64, L)
                pva = (inv_ar * (Kr_va @ c) + inv_ae * (Ke_va @ c) + ym64).float() + add_va
                pte = (inv_ar * (Kr_te @ c) + inv_ae * (Ke_te @ c) + ym64).float() + add_te
                vm = float(((pva - Yva) ** 2).mean().item())
                tm = float(((pte - Yte) ** 2).mean().item())
                trials.append({"alpha_raw": float(ar), "alpha_emb": float(ae), "val_mse": vm, "test_mse": tm})
                if best is None or vm < best["val_mse"]:
                    best = {"alpha_raw": float(ar), "alpha_emb": float(ae), "val_mse": vm, "test_mse": tm}
    else:
        # Block CG on rescaled primal variables u_r = sqrt(ar)*w_r, u_e = sqrt(ae)*w_e
        # System: (M^T M + I) u = M^T Yc, where M = [Zr/sqrt(ar), Ze/sqrt(ae)]
        rhs_r_base = Zr_tr.T @ Yc
        rhs_e_base = Ze_tr.T @ Yc
        for ar in alphas_raw:
            s_r = 1.0 / math.sqrt(float(ar))
            for ae in alphas_emb:
                s_e = 1.0 / math.sqrt(float(ae))
                rhs = torch.cat([s_r * rhs_r_base, s_e * rhs_e_base], dim=0)
                def mv(U):
                    Ur, Ue = U[:Dr], U[Dr:]
                    pred = s_r * (Zr_tr @ Ur) + s_e * (Ze_tr @ Ue)
                    out_r = s_r * (Zr_tr.T @ pred) + Ur
                    out_e = s_e * (Ze_tr.T @ pred) + Ue
                    return torch.cat([out_r, out_e], dim=0)
                U, iters, rel = cg_solve_normal_eq(mv, rhs, max_iter=150, tol=1e-5)
                Wr = s_r * U[:Dr]
                We = s_e * U[Dr:]
                pva = (Zr_va @ Wr + Ze_va @ We + ym) + add_va
                pte = (Zr_te @ Wr + Ze_te @ We + ym) + add_te
                vm = float(((pva - Yva) ** 2).mean().item())
                tm = float(((pte - Yte) ** 2).mean().item())
                trials.append({"alpha_raw": float(ar), "alpha_emb": float(ae), "val_mse": vm, "test_mse": tm,
                               "cg_iters": iters, "cg_rel": rel})
                if best is None or vm < best["val_mse"]:
                    best = {"alpha_raw": float(ar), "alpha_emb": float(ae), "val_mse": vm, "test_mse": tm}
    return best, trials


def fit_residual_adamw(Etr, Eva, Ete, Rtr, Rva, Rte, base_va, base_te, Yva, Yte,
                       lrs=(1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3), batch_size=256,
                       epochs=20, patience=3, seeds=(42, 43, 44)):
    """Table-7 style AdamW Linear Head (Dropout 0.1 + Linear) predicting residuals."""
    D = Etr.shape[1]
    H = Rtr.shape[1]
    N = Etr.shape[0]

    def run_one(lr, seed):
        set_seed(seed)
        head = nn.Sequential(nn.Dropout(0.1), nn.Linear(D, H)).cuda()
        # Zero-init linear layer so Epoch 0 starts exactly at Raw Linear!
        nn.init.zeros_(head[1].weight)
        nn.init.zeros_(head[1].bias)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(N / batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.3)

        best_val = float(((base_va - Yva) ** 2).mean().item())
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        best_ep = 0
        bad = 0

        for ep in range(1, epochs + 1):
            head.train()
            perm = torch.randperm(N, device="cuda")
            for i in range(0, N, batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = head(Etr[idx])
                    loss = nn.functional.mse_loss(pred.float(), Rtr[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 0.5)
                opt.step()
                sched.step()
            head.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pva = base_va + head(Eva).float()
            vm = float(((pva - Yva) ** 2).mean().item())
            if vm < best_val - 1e-7:
                best_val = vm
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                best_ep = ep
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        head.load_state_dict({k: v.cuda() for k, v in best_state.items()})
        head.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pte = base_te + head(Ete).float()
        tm = float(((pte - Yte) ** 2).mean().item())
        return best_val, tm, best_ep

    # Tune LR on seed 42
    tune_res = []
    best_lr, best_v = None, float("inf")
    for lr in lrs:
        vm, tm, ep = run_one(lr, seeds[0])
        tune_res.append({"lr": lr, "val_mse": vm, "test_mse": tm, "best_epoch": ep})
        if vm < best_v:
            best_v, best_lr = vm, lr

    # Run all seeds with selected LR
    seed_tms, seed_vms, seed_eps = [], [], []
    for s in seeds:
        vm, tm, ep = run_one(best_lr, s)
        seed_vms.append(vm); seed_tms.append(tm); seed_eps.append(ep)

    return {
        "selected_lr": best_lr,
        "val_mse_mean": float(np.mean(seed_vms)),
        "test_mse_mean": float(np.mean(seed_tms)),
        "test_mse_sd": float(np.std(seed_tms, ddof=1)) if len(seed_tms) > 1 else 0.0,
        "best_epochs": seed_eps,
        "tune_trials": tune_res,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = load_protocol()
    summary_rows = []

    for task in TASKS:
        print(f"\n==================== TASK: {task} ====================", flush=True)
        (_, ds_dict, meta, _), = R.prepare_task(task, p)

        # Raw data & baseline once per task
        raw_only = {sp: dict(zip(("X_raw", "Y"), stack_fc(ds_dict[sp]))) for sp in ("train", "val", "test")}
        b0 = fit_raw_linear(raw_only, task)
        print(f"[B0 Raw Linear] variant={b0['variant']} alpha={b0['alpha']:g} "
              f"val={b0['val_mse']:.5f} test={b0['test_mse']:.5f}", flush=True)

        # Prepare raw inputs matching selected variant
        if b0["variant"] == "nlinear":
            b_tr = raw_only["train"]["X_raw"][:, -1:]
            b_va = raw_only["val"]["X_raw"][:, -1:]
            b_te = raw_only["test"]["X_raw"][:, -1:]
        else:
            b_tr = b_va = b_te = np.zeros((1, 1), dtype=np.float32)

        Xr_tr = raw_only["train"]["X_raw"] - b_tr
        Xr_va = raw_only["val"]["X_raw"] - b_va
        Xr_te = raw_only["test"]["X_raw"] - b_te
        Yr_tr = raw_only["train"]["Y"] - b_tr
        Y_va_t = torch.from_numpy(raw_only["val"]["Y"]).cuda().float()
        Y_te_t = torch.from_numpy(raw_only["test"]["Y"]).cuda().float()
        Yr_tr_t = torch.from_numpy(Yr_tr).cuda().float()
        add_va_t = torch.from_numpy(b_va).cuda().float()
        add_te_t = torch.from_numpy(b_te).cuda().float()

        Zr_tr, Zr_va, Zr_te = zscore_gpu(Xr_tr, Xr_va, Xr_te)

        # Residuals from Stage 1 Raw Linear
        R_tr_t = torch.from_numpy(raw_only["train"]["Y"] - b0["pred_tr"]).cuda().float()
        R_va_t = torch.from_numpy(raw_only["val"]["Y"] - b0["pred_va"]).cuda().float()
        R_te_t = torch.from_numpy(raw_only["test"]["Y"] - b0["pred_te"]).cuda().float()
        base_va_t = torch.from_numpy(b0["pred_va"]).cuda().float()
        base_te_t = torch.from_numpy(b0["pred_te"]).cuda().float()

        # Alphas grids
        alphas_emb = [1e1, 1e2, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 1e8]
        # Raw alpha grid centered around best alpha
        a_star = b0["alpha"]
        alphas_raw = sorted(set([
            max(1e-3, a_star / 100), max(1e-3, a_star / 10), a_star,
            a_star * 10, a_star * 100, 1e-3, 1e1, 1e3, 1e4,
        ]))

        for mname, size, hf_rev, ckpt in MODELS:
            t0 = time.time()
            print(f"\n--- {task} | {mname} ({size}) ---", flush=True)
            data = extract_embeddings(size, hf_rev, ckpt, ds_dict, batch_size=256)
            print(f"  extracted E={data['train']['E'].shape} in {time.time() - t0:.1f}s", flush=True)

            Ze_tr, Ze_va, Ze_te = zscore_gpu(data["train"]["E"], data["val"]["E"], data["test"]["E"])

            # B1: Emb Only (Ridge, RevIN-denorm)
            m_tr = torch.from_numpy(data["train"]["mean"]).cuda().float()
            s_tr = torch.from_numpy(data["train"]["std"]).cuda().float()
            m_va = torch.from_numpy(data["val"]["mean"]).cuda().float()
            s_va = torch.from_numpy(data["val"]["std"]).cuda().float()
            m_te = torch.from_numpy(data["test"]["mean"]).cuda().float()
            s_te = torch.from_numpy(data["test"]["std"]).cuda().float()
            Ytr_revin = (torch.from_numpy(raw_only["train"]["Y"]).cuda().float() - m_tr) / s_tr

            b1_revin, _ = solve_single_ridge(
                Ze_tr, Ze_va, Ze_te, Ytr_revin, Y_va_t, Y_te_t, alphas_emb,
                denorm_va=lambda p: p * s_va + m_va,
                denorm_te=lambda p: p * s_te + m_te,
            )
            print(f"  [B1 Emb-Only Ridge (RevIN)] a={b1_revin['alpha']:g} "
                  f"val={b1_revin['val_mse']:.5f} test={b1_revin['test_mse']:.5f}", flush=True)

            # M1: Joint Linear Skip with separate (alpha_raw, alpha_emb)
            t1 = time.time()
            m1, m1_trials = solve_joint_skip_ridge(
                Zr_tr, Zr_va, Zr_te, Ze_tr, Ze_va, Ze_te,
                Yr_tr_t, Y_va_t, Y_te_t,
                alphas_raw=alphas_raw, alphas_emb=alphas_emb,
                add_va=add_va_t, add_te=add_te_t,
            )
            print(f"  [M1 Joint Skip Ridge] a_raw={m1['alpha_raw']:g} a_emb={m1['alpha_emb']:g} "
                  f"val={m1['val_mse']:.5f} test={m1['test_mse']:.5f} ({time.time() - t1:.1f}s)", flush=True)

            # M2a: Residual Forecasting (Ridge)
            t2 = time.time()
            m2a, m2a_trials = solve_single_ridge(
                Ze_tr, Ze_va, Ze_te, R_tr_t, Y_va_t, Y_te_t, alphas_emb + [1e12],
                denorm_va=lambda p: base_va_t + p,
                denorm_te=lambda p: base_te_t + p,
            )
            print(f"  [M2a Residual Ridge]  a_emb={m2a['alpha']:g} "
                  f"val={m2a['val_mse']:.5f} test={m2a['test_mse']:.5f} ({time.time() - t2:.1f}s)", flush=True)

            # M2b: Residual Forecasting (AdamW Table-7 head, zero-init)
            t3 = time.time()
            m2b = fit_residual_adamw(
                Ze_tr, Ze_va, Ze_te, R_tr_t, R_va_t, R_te_t,
                base_va_t, base_te_t, Y_va_t, Y_te_t,
            )
            print(f"  [M2b Residual AdamW]  lr={m2b['selected_lr']:g} ep={m2b['best_epochs']} "
                  f"val={m2b['val_mse_mean']:.5f} test={m2b['test_mse_mean']:.5f}±{m2b['test_mse_sd']:.5f} "
                  f"({time.time() - t3:.1f}s)", flush=True)

            res = {
                "task": task, "model": mname, "size": size,
                "raw_linear": {k: v for k, v in b0.items() if not k.startswith("pred_")},
                "emb_only_ridge_revin": b1_revin,
                "joint_skip_ridge": m1,
                "residual_ridge": m2a,
                "residual_adamw": m2b,
                "joint_skip_trials": m1_trials,
                "residual_ridge_trials": m2a_trials,
            }
            atomic_json(OUT_DIR / f"{task}__{mname}.json", res)

            summary_rows.append({
                "task": task, "model": mname,
                "raw_linear_test": b0["test_mse"],
                "emb_only_ridge_test": b1_revin["test_mse"],
                "joint_skip_test": m1["test_mse"],
                "joint_skip_gain_pct": 100.0 * (b0["test_mse"] - m1["test_mse"]) / b0["test_mse"],
                "residual_ridge_test": m2a["test_mse"],
                "residual_ridge_gain_pct": 100.0 * (b0["test_mse"] - m2a["test_mse"]) / b0["test_mse"],
                "residual_adamw_test": m2b["test_mse_mean"],
                "residual_adamw_sd": m2b["test_mse_sd"],
                "residual_adamw_gain_pct": 100.0 * (b0["test_mse"] - m2b["test_mse_mean"]) / b0["test_mse"],
            })

            del Ze_tr, Ze_va, Ze_te, data
            gc.collect()
            torch.cuda.empty_cache()

    import pandas as pd
    df = pd.DataFrame(summary_rows)
    df.to_csv(OUT_DIR / "summary.csv", index=False)
    print("\n==================== SUMMARY ====================", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
