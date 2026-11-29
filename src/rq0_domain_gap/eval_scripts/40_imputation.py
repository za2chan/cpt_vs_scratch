#!/usr/bin/env python3
"""Experiment 3: zero-shot masked reconstruction (imputation) on 7 manufacturing + 3 general tasks.

Forward = imputation_eval/scripts/01_run_models.py se_batch (= train.py masked_loss): per-window normalization
(mean/std over the observed points of the window), seq mask from the 8-point patch mask, model(x_enc, input_mask,
mask) with the pretrained reconstruction head (no head training), bf16 autocast, squared error on masked observed
points in the normalized space. Baselines: mean (= predict 0) and linear interpolation (imputation_eval rule).

Masks: random30 = cpt_vs_scratch/train/data.patch_mask (19 of 64 patches; TEP (500 observed, 12 left-pad) -> 18 of
62 fully observed patches, v3's restrict_to_observed rule). sk_chemical (length 16 = 2 patches): 1 patch (50%),
chosen uniformly per window -> reported separately. Seeds: SeedSequence([20261122, task_tag, 1]).

Windows (input contexts of the evaluation test split, every channel as its own univariate window):
  tep / sk_chemical / hydraulic_system: test windows of the Table-7 classification split x channels
  samyang / coal_fired_boiler: test forecast contexts (512) of the Table-7 split (univariate target)
  mcmaster: imputation_eval mcmaster_v (7,022 voltage) + mcmaster_i (current, constant windows dropped) windows
            AND its random30 masks (identical to imputation_eval)
  turning_chatter: all 2,124 chunks x 8 windows of turning_chatter_eval/data/windows.npy
  ETTh1 / weather / exchange_rate: test lookback windows (Autoformer split, channel independent)
Windows with zero variance over observed points are dropped; if more than 50,000 windows remain, a fixed
subsample of 50,000 is drawn with default_rng(SeedSequence([20261122, task_tag, 0])).

  python 40_imputation.py build        # windows, masks, baselines (CPU)
  python 40_imputation.py run [ENC..]  # vanilla_large, v3_large (GPU)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RES, PRJ, ENCODERS, MFG_T7, GEN, HF_REV_LARGE, atomic_json, load_protocol, sha  # noqa: E402
sys.path.insert(0, str(PRJ / "cpt_vs_scratch/train"))
from data import patch_mask  # noqa: E402

D = DATA / "imputation"; OUT = RES / "imputation"
SEED = 20261122; CAP = 50000; PL = 8
TASKS = ["tep", "sk_chemical", "hydraulic_system", "samyang", "coal_fired_boiler", "mcmaster", "turning_chatter"] + GEN
TAG = {t: i + 1 for i, t in enumerate(TASKS)}


def task_windows(task):
    """-> X float32 [N, L], observed int [N] (left padding = L - observed), meta DataFrame (group, channel)."""
    if task in ("tep", "sk_chemical", "hydraulic_system", "samyang", "coal_fired_boiler"):
        import run_eval_tuned as R
        (sub, ds, meta, kind), = R.prepare_task(task, load_protocol())
        te = ds["test"]
        if kind == "forecasting":
            X = np.stack([te.values[t - 512:t] for t in te.starts]).astype(np.float32)
            return X, np.full(len(X), 512), pd.DataFrame({"group": np.arange(len(X)), "channel": 0})
        xs = np.stack([te[i][0].numpy() for i in range(len(te))]).astype(np.float32)   # [N, C, L]
        N, C, L = xs.shape
        X = xs.reshape(N * C, L)
        obs = np.full(len(X), L)
        if task == "tep":   # 500 -> left pad to 512 (as in the classification protocol)
            X = np.pad(X, ((0, 0), (512 - L, 0))); obs[:] = L
        return X, obs, pd.DataFrame({"group": np.repeat(np.arange(N), C), "channel": np.tile(np.arange(C), N)})
    if task == "mcmaster":
        ie = PRJ / "imputation_eval/data"; parts = []
        for ch in ("v", "i"):
            X = np.load(ie / f"mcmaster_{ch}_X.npy"); m = pd.read_csv(ie / f"mcmaster_{ch}_meta.csv")
            parts.append((X, m.assign(channel=ch), np.load(ie / f"mcmaster_{ch}_mask_random30.npy")))
        X = np.concatenate([p[0] for p in parts]); M = pd.concat([p[1] for p in parts], ignore_index=True)
        return X, np.full(len(X), 512), M[["group", "channel"]].assign(premask=True), np.concatenate([p[2] for p in parts])
    if task == "turning_chatter":
        W = np.load(PRJ / "turning_chatter_eval/data/windows.npy"); N, K, L = W.shape
        return W.reshape(N * K, L).astype(np.float32), np.full(N * K, L), pd.DataFrame({"group": np.repeat(np.arange(N), K), "channel": 0})
    import importlib.util
    spec = importlib.util.spec_from_file_location("gf", str(Path(__file__).resolve().parent / "30_general_forecast.py"))
    gf = importlib.util.module_from_spec(spec); spec.loader.exec_module(gf)
    z, org, sub, meta = gf.load(task)
    X, _, ch = gf.windows(z, org["test"])
    return X.astype(np.float32), np.full(len(X), 512), pd.DataFrame({"group": np.repeat(org["test"], z.shape[1]), "channel": ch})


def normalize(X, obs):
    L = X.shape[1]; w = (np.arange(L)[None] >= (L - obs)[:, None]).astype(np.float64)
    n = w.sum(1, keepdims=True); mu = (X * w).sum(1, keepdims=True) / n
    sd = np.sqrt((((X - mu) ** 2) * w).sum(1, keepdims=True) / n).clip(min=1e-8)
    return (X - mu) / sd * w, w, sd[:, 0]


def build():
    D.mkdir(parents=True, exist_ok=True); rows = []
    for task in TASKS:
        t0 = time.time(); r = task_windows(task)
        X, obs, meta = r[:3]; pre = r[3] if len(r) > 3 else None
        L = X.shape[1]; Xn, w, sd = normalize(X.astype(np.float64), obs)
        # drop windows with (numerically) zero variance over the observed points
        raw_sd = np.array([X[i, L - obs[i]:].astype(np.float64).std() for i in range(len(X))])
        keep = raw_sd > 1e-8 * np.maximum(1.0, np.abs(X).max(1))
        n_all, n_const = len(X), int((~keep).sum())
        idx = np.flatnonzero(keep)
        if len(idx) > CAP:
            idx = np.sort(np.random.default_rng(np.random.SeedSequence([SEED, TAG[task], 0])).choice(idx, CAP, replace=False))
        X, obs, meta, Xn, w = X[idx], obs[idx], meta.iloc[idx].reset_index(drop=True), Xn[idx], w[idx]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG[task], 1]))
        if task == "sk_chemical":
            pm = np.ones((len(X), 2), np.uint8); pm[np.arange(len(X)), rng.integers(0, 2, len(X))] = 0
            mask_desc = "1 of 2 patches (50%)"
        elif pre is not None:
            pm = pre[idx]; mask_desc = "imputation_eval random30 masks (19 of 64)"
        else:
            pm = patch_mask(obs.astype(np.int64), rng); mask_desc = f"patch_mask: {int((1 - pm[0]).sum())} of {pm.shape[1]} patches"
        seq = np.repeat(pm, PL, axis=1).astype(bool)
        tgt = (~seq) & (w > 0)
        t = np.arange(L); lin = np.empty(len(X)); cnt = tgt.sum(1).astype(np.float64)
        for i in range(len(X)):
            o = seq[i] & (w[i] > 0); pred = np.interp(t[tgt[i]], t[o], Xn[i, o]); lin[i] = ((pred - Xn[i, tgt[i]]) ** 2).sum()
        mean = ((Xn ** 2) * tgt).sum(1)
        assert (cnt > 0).all() and np.isfinite(lin).all()
        np.save(D / f"{task}_X.npy", X.astype(np.float32)); np.save(D / f"{task}_obs.npy", obs.astype(np.int64))
        np.save(D / f"{task}_mask.npy", pm); meta.to_csv(D / f"{task}_meta.csv", index=False)
        np.savez(D / f"{task}_base_se.npz", mean=mean, linear=lin, count=cnt)
        row = dict(task=task, seq_len=L, n_windows_total=n_all, n_constant_dropped=n_const, n_eval=len(X),
                   subsampled=bool(n_all - n_const > CAP), subsample_seed=f"SeedSequence([{SEED},{TAG[task]},0])" if n_all - n_const > CAP else None,
                   mask=mask_desc, mask_ratio_obs=float(cnt.sum() / w.sum()),
                   mean_mse=float(mean.sum() / cnt.sum()), linear_mse=float(lin.sum() / cnt.sum()), X_sha256=sha(X.astype(np.float32)))
        rows.append(row); print(row, f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(D / "windows_summary.csv", index=False)


def load_full_model(label):
    from momentfm import MOMENTPipeline
    from huggingface_hub import snapshot_download
    snap = snapshot_download("AutonLab/MOMENT-1-large", revision=HF_REV_LARGE, local_files_only=True)
    torch.manual_seed(0)
    model = MOMENTPipeline.from_pretrained(snap, model_kwargs={"task_name": "reconstruction", "freeze_encoder": True,
                                                               "freeze_embedder": True, "freeze_head": True})
    model.init()
    if ENCODERS[label] != "vanilla":
        ck = torch.load(ENCODERS[label], map_location="cpu", weights_only=False)
        st = ck["model_state_dict"] if "model_state_dict" in ck else ck
        res = model.load_state_dict(st, strict=True); assert not res.missing_keys and not res.unexpected_keys
    model.eval().requires_grad_(False).cuda()
    if hasattr(model.encoder, "gradient_checkpointing_disable"):
        model.encoder.gradient_checkpointing_disable()
    return model


@torch.no_grad()
def se_batch(model, x, im, pm):
    """imputation_eval se_batch with a general input mask: x [B,L] raw, im [B,L] 1=observed, pm [B,L/8] 1=visible."""
    x = x.unsqueeze(1); w = im.unsqueeze(1).float()
    n = w.sum(-1, keepdim=True).clamp(min=1.0); mean = (x * w).sum(-1, keepdim=True) / n
    std = (((x - mean) ** 2 * w).sum(-1, keepdim=True) / n).sqrt().clamp(min=1e-8); xn = (x - mean) / std * w
    seq_mask = pm.float().repeat_interleave(PL, dim=1); target = (1 - seq_mask) * im
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x_enc=xn, input_mask=im, mask=seq_mask)
    sq = (out.reconstruction.float() - xn) ** 2 * target.unsqueeze(1)
    return sq.sum(dim=(1, 2)).double().cpu().numpy(), target.sum(-1).double().cpu().numpy()


def run(labels):
    OUT.mkdir(parents=True, exist_ok=True)
    for label in labels:
        f = OUT / f"{label}.npz"
        if f.exists():
            print("SKIP", label); continue
        t0 = time.time(); model = load_full_model(label); res = {}
        for task in TASKS:
            X = torch.from_numpy(np.load(D / f"{task}_X.npy")); obs = np.load(D / f"{task}_obs.npy"); pm = torch.from_numpy(np.load(D / f"{task}_mask.npy"))
            L = X.shape[1]; im = torch.from_numpy((np.arange(L)[None] >= (L - obs)[:, None]).astype(np.int64))
            base = np.load(D / f"{task}_base_se.npz")
            se, cnt = [], []
            for j in range(0, len(X), 2048):
                a, b = se_batch(model, X[j:j + 2048].cuda(), im[j:j + 2048].cuda(), pm[j:j + 2048].cuda()); se.append(a); cnt.append(b)
            se, cnt = np.concatenate(se), np.concatenate(cnt)
            assert np.isfinite(se).all() and np.allclose(cnt, base["count"]), task
            res[task] = se
            print(f"  {label} {task}: masked MSE {se.sum()/cnt.sum():.4f} (mean {base['mean'].sum()/cnt.sum():.4f}, "
                  f"linear {base['linear'].sum()/cnt.sum():.4f})", flush=True)
        np.savez(f.with_suffix(".tmp.npz"), **res); f.with_suffix(".tmp.npz").rename(f)
        print(f"DONE {label} {time.time()-t0:.0f}s", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(sys.argv[2:] or list(ENCODERS))
