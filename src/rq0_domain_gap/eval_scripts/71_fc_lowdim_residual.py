#!/usr/bin/env python3
"""Test whether high embedding dimensionality (65,536) caused residual weights -> 0.
Compresses frozen v3_large embeddings via:
  1. mean_pool  (1,024 dims)
  2. last_patch (1,024 dims)
  3. last4_patches (4,096 dims)
  4. PCA top-k  (k in 16, 32, 64, 128, 256, 512; fit on train only)
and evaluates Residual Ridge + Joint Skip Ridge on samyang & coal_fired_boiler.
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RES, HF_REV_LARGE, V3_LARGE, RIDGE_ALPHAS, RidgePath, atomic_json, load_protocol)  # noqa: E402
import run_eval_tuned as R  # noqa: E402
from mfm.models.moment.embedding_cache import _run_frozen_encoder  # noqa: E402

OUT_DIR = RES / "fc_skip_residual"
TASKS = ["samyang", "coal_fired_boiler"]


def stack_fc(ds):
    h = ds.horizon
    X = np.stack([ds.values[t - 512:t] for t in ds.starts]).astype(np.float32)
    Y = np.stack([ds.values[t:t + h] for t in ds.starts]).astype(np.float32)
    return X, Y


@torch.no_grad()
def extract_patch_embs(ds_dict, batch_size=256):
    p = load_protocol()
    p["size"] = "large"
    p["hf_revision"] = HF_REV_LARGE
    model = R.load_encoder(p, V3_LARGE)
    out = {}
    for split in ("train", "val", "test"):
        X_raw, Y = stack_fc(ds_dict[split])
        n = len(X_raw)
        embs = []
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X_raw[i:i + batch_size]).unsqueeze(1).cuda()
            mb = torch.ones((len(xb), 512), dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc, _, _ = _run_frozen_encoder(model, xb, mb, task="forecasting")
            # enc: [B, 1, 64, 1024] -> [B, 64, 1024]
            embs.append(enc.float().squeeze(1).cpu().numpy().astype(np.float32))
        out[split] = {"X_raw": X_raw, "Y": Y, "P": np.concatenate(embs, axis=0)}
    del model
    torch.cuda.empty_cache()
    return out


def mse_np(P, Y):
    return float(np.mean((P.astype(np.float64) - Y.astype(np.float64)) ** 2))


def fit_raw_linear(data):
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
                best = {
                    "variant": variant, "alpha": float(a),
                    "val_mse": v, "test_mse": mse_np(rp.predict(fte, a) + bte, Yte),
                    "pred_tr": rp.predict(ftr, a) + btr,
                    "pred_va": pva,
                    "pred_te": rp.predict(fte, a) + bte,
                    "ftr": ftr, "gtr": gtr, "fva": fva, "fte": fte,
                    "bva": bva, "bte": bte,
                }
    return best


def eval_residual_ridge(Ftr, Fva, Fte, Rtr, base_va, base_te, Yva, Yte, alphas):
    """Exact SVD-based RidgePath on low-dim features F -> residual R."""
    rp = RidgePath(Ftr, Rtr, gpu=True)
    best = {"alpha": float("inf"), "val_mse": mse_np(base_va, Yva), "test_mse": mse_np(base_te, Yte)}
    for a in alphas:
        pva = base_va + rp.predict(Fva, a)
        vm = mse_np(pva, Yva)
        if vm < best["val_mse"] - 1e-12:
            pte = base_te + rp.predict(Fte, a)
            best = {"alpha": float(a), "val_mse": vm, "test_mse": mse_np(pte, Yte)}
    return best


def eval_joint_skip_exact(Xr_tr, Xr_va, Xr_te, Fe_tr, Fe_va, Fe_te, Ytr, Yva, Yte, bva, bte, alphas_raw, alphas_emb):
    """Exact Primal Cholesky (since D_r + D_e <= 4608) in float64 on GPU!"""
    def zstd(tr, va, te):
        tr = torch.as_tensor(tr, dtype=torch.float64, device="cuda")
        va = torch.as_tensor(va, dtype=torch.float64, device="cuda")
        te = torch.as_tensor(te, dtype=torch.float64, device="cuda")
        mu = tr.mean(0); sd = tr.std(0, unbiased=False); sd[sd < 1e-8] = 1.0
        return (tr - mu) / sd, (va - mu) / sd, (te - mu) / sd

    Zr_tr, Zr_va, Zr_te = zstd(Xr_tr, Xr_va, Xr_te)
    Ze_tr, Ze_va, Ze_te = zstd(Fe_tr, Fe_va, Fe_te)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.float64, device="cuda")
    ym = Ytr_t.mean(0, keepdim=True)
    Yc = Ytr_t - ym

    Dr, De = Zr_tr.shape[1], Ze_tr.shape[1]
    Grr = Zr_tr.T @ Zr_tr
    Gre = Zr_tr.T @ Ze_tr
    Gee = Ze_tr.T @ Ze_tr
    G = torch.cat([torch.cat([Grr, Gre], dim=1), torch.cat([Gre.T, Gee], dim=1)], dim=0)
    G = 0.5 * (G + G.T)
    rhs = torch.cat([Zr_tr.T @ Yc, Ze_tr.T @ Yc], dim=0)
    Zva = torch.cat([Zr_va, Ze_va], dim=1)
    Zte = torch.cat([Zr_te, Ze_te], dim=1)
    Yva_t = torch.as_tensor(Yva, dtype=torch.float64, device="cuda")
    Yte_t = torch.as_tensor(Yte, dtype=torch.float64, device="cuda")
    bva_t = torch.as_tensor(bva, dtype=torch.float64, device="cuda")
    bte_t = torch.as_tensor(bte, dtype=torch.float64, device="cuda")

    best = None
    idx_r = torch.arange(Dr, device="cuda")
    idx_e = torch.arange(Dr, Dr + De, device="cuda")
    for ar in alphas_raw:
        for ae in alphas_emb:
            A = G.clone()
            A[idx_r, idx_r] += float(ar)
            A[idx_e, idx_e] += float(ae)
            L = torch.linalg.cholesky(A)
            W = torch.cholesky_solve(rhs, L)
            pva = Zva @ W + ym + bva_t
            vm = float(((pva - Yva_t) ** 2).mean().item())
            if best is None or vm < best["val_mse"] - 1e-12:
                pte = Zte @ W + ym + bte_t
                tm = float(((pte - Yte_t) ** 2).mean().item())
                best = {"alpha_raw": float(ar), "alpha_emb": float(ae), "val_mse": vm, "test_mse": tm}
    return best


def compute_pca_gpu(Etr, Eva, Ete, max_k=512):
    """Randomized PCA on GPU (fit strictly on train)."""
    Xtr = torch.from_numpy(Etr).cuda().float()
    mu = Xtr.mean(0, keepdim=True)
    Xtr_c = Xtr - mu
    _, _, V = torch.pca_lowrank(Xtr_c, q=max_k, center=False, niter=3)
    # V: [D, max_k]
    Ptr = (Xtr_c @ V).cpu().numpy()
    del Xtr, Xtr_c
    Xva = torch.from_numpy(Eva).cuda().float()
    Pva = ((Xva - mu) @ V).cpu().numpy()
    del Xva
    Xte = torch.from_numpy(Ete).cuda().float()
    Pte = ((Xte - mu) @ V).cpu().numpy()
    del Xte, V, mu
    torch.cuda.empty_cache()
    return Ptr, Pva, Pte


def main():
    p = load_protocol()
    all_rows = []
    alphas_res = [float(10 ** k) for k in np.arange(-1, 8.01, 0.5)]
    alphas_emb_joint = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e12]

    for task in TASKS:
        print(f"\n==================== {task} (v3_large) ====================", flush=True)
        (_, ds_dict, _, _), = R.prepare_task(task, p)
        t0 = time.time()
        data = extract_patch_embs(ds_dict, batch_size=256)
        print(f"  extracted P={data['train']['P'].shape} in {time.time() - t0:.1f}s", flush=True)

        b0 = fit_raw_linear(data)
        print(f"  [Raw Linear] variant={b0['variant']} a={b0['alpha']:g} "
              f"val={b0['val_mse']:.5f} test={b0['test_mse']:.5f}", flush=True)

        Rtr = data["train"]["Y"].astype(np.float64) - b0["pred_tr"]
        Yva = data["val"]["Y"].astype(np.float64)
        Yte = data["test"]["Y"].astype(np.float64)

        a_star = b0["alpha"]
        alphas_raw_joint = sorted(set([max(1e-3, a_star / 10), a_star, a_star * 10, 1e-3, 1e1, 1e3]))

        # Build compressed feature sets
        Ptr, Pva, Pte = data["train"]["P"], data["val"]["P"], data["test"]["P"]
        feats = [
            ("mean_pool (1024)", Ptr.mean(1), Pva.mean(1), Pte.mean(1)),
            ("last_patch (1024)", Ptr[:, -1, :], Pva[:, -1, :], Pte[:, -1, :]),
            ("last4_patches (4096)", Ptr[:, -4:, :].reshape(len(Ptr), -1),
             Pva[:, -4:, :].reshape(len(Pva), -1), Pte[:, -4:, :].reshape(len(Pte), -1)),
        ]

        # PCA on flattened 65,536
        t_pca = time.time()
        Etr_flat = Ptr.reshape(len(Ptr), -1)
        Eva_flat = Pva.reshape(len(Pva), -1)
        Ete_flat = Pte.reshape(len(Pte), -1)
        pca_tr, pca_va, pca_te = compute_pca_gpu(Etr_flat, Eva_flat, Ete_flat, max_k=512)
        print(f"  computed PCA-512 in {time.time() - t_pca:.1f}s", flush=True)
        for k in (16, 32, 64, 128, 256, 512):
            feats.append((f"pca_{k}", pca_tr[:, :k], pca_va[:, :k], pca_te[:, :k]))

        for name, ftr, fva, fte in feats:
            res_r = eval_residual_ridge(ftr, fva, fte, Rtr, b0["pred_va"], b0["pred_te"], Yva, Yte, alphas_res)
            # Only run exact joint Cholesky for D <= 1024 (instant!)
            if ftr.shape[1] <= 1024:
                j_r = eval_joint_skip_exact(
                    b0["ftr"], b0["fva"], b0["fte"], ftr, fva, fte,
                    b0["gtr"], Yva, Yte, b0["bva"], b0["bte"],
                    alphas_raw_joint, alphas_emb_joint,
                )
            else:
                j_r = {"alpha_raw": None, "alpha_emb": None, "val_mse": None, "test_mse": None}

            d_res = 100.0 * (b0["test_mse"] - res_r["test_mse"]) / b0["test_mse"]
            d_jnt = (100.0 * (b0["test_mse"] - j_r["test_mse"]) / b0["test_mse"]) if j_r["test_mse"] is not None else float("nan")
            print(f"  {name:22s} | ResRidge: val={res_r['val_mse']:.5f} test={res_r['test_mse']:.5f} "
                  f"(a={res_r['alpha']:g}, gain={d_res:+.2f}%) | "
                  f"JointSkip: val={str(round(j_r['val_mse'],5)) if j_r['val_mse'] else '—':>7s} "
                  f"test={str(round(j_r['test_mse'],5)) if j_r['test_mse'] else '—':>7s} "
                  f"(a_e={j_r['alpha_emb']}, gain={d_jnt:+.2f}%)", flush=True)

            all_rows.append({
                "task": task, "repr": name, "dim": int(ftr.shape[1]),
                "raw_val": b0["val_mse"], "raw_test": b0["test_mse"],
                "res_alpha": res_r["alpha"], "res_val": res_r["val_mse"], "res_test": res_r["test_mse"],
                "res_gain_pct": d_res,
                "joint_a_raw": j_r["alpha_raw"], "joint_a_emb": j_r["alpha_emb"],
                "joint_val": j_r["val_mse"], "joint_test": j_r["test_mse"],
                "joint_gain_pct": d_jnt if j_r["test_mse"] is not None else None,
            })

        del data, Ptr, Pva, Pte, Etr_flat, Eva_flat, Ete_flat, pca_tr, pca_va, pca_te
        gc.collect()
        torch.cuda.empty_cache()

    atomic_json(OUT_DIR / "lowdim_v3_large.json", all_rows)
    print("\nSaved lowdim_v3_large.json", flush=True)


if __name__ == "__main__":
    main()
