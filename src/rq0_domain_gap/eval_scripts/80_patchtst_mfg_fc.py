#!/usr/bin/env python3
"""Train supervised PatchTST (Nie et al., ICLR 2023) on the 2 manufacturing forecasting tasks
(samyang, coal_fired_boiler) using the exact same splits, scaling, and ground_truth.npy check
as rq0_domain_gap_eval/scripts/10_mfg_baselines.py and final_retrain_v3_eval.

Protocol:
  - Channel-independent univariate windows [N, 512] -> [N, H]
  - Exact gt_check against vanilla_large & v3_large ground_truth.npy (all 5 head seeds)
  - Standard PatchTST: RevIN (non-affine) + Patching (P=16, S=8, end replicate pad -> 64 patches)
    + Transformer Encoder + Flatten Linear Head
  - Validation-only HP tuning on seed 42: lr in {1e-4, 3e-4, 1e-3} x {small(d64,L2,drop0.3), base(d128,L3,drop0.2)}
  - Final evaluation on 5 seeds (42, 43, 44, 45, 46), reporting test MSE and MAE (mean +- SD).
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, V3E, atomic_json, load_protocol  # noqa: E402
import run_eval_tuned as R  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
OUT_JSON = RES / "patchtst_mfg_fc.json"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stack_fc(ds):
    h = ds.horizon
    X = np.stack([ds.values[t - 512:t] for t in ds.starts]).astype(np.float32)
    Y = np.stack([ds.values[t:t + h] for t in ds.starts]).astype(np.float32)
    return X, Y


def gt_check(subtask, y):
    for lab in ("vanilla_large", "v3_large"):
        for s in SEEDS:
            gt = np.load(V3E / f"results/eval_tuned/{lab}/seed_{s}/{subtask}/ground_truth.npy")
            assert gt.reshape(len(y), -1).shape == y.shape and np.allclose(gt.reshape(len(y), -1), y, atol=1e-5), (subtask, lab, s)
    return True


class PatchTST(nn.Module):
    """Standard Channel-Independent PatchTST (Nie et al., ICLR 2023)."""
    def __init__(self, seq_len=512, pred_len=6, patch_len=16, stride=8,
                 d_model=128, n_heads=16, d_ff=256, n_layers=3, dropout=0.2, head_dropout=0.0):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        # Replicate-pad end by stride -> 64 patches for L=512, P=16, S=8
        self.num_patches = (seq_len - patch_len) // stride + 2
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.empty(1, self.num_patches, d_model))
        nn.init.uniform_(self.pos_emb, -0.02, 0.02)
        self.in_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, norm=nn.LayerNorm(d_model))
        self.head_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x):
        # x: [B, L]
        # Non-affine RevIN (exact PatchTST instance normalization)
        mu = x.mean(dim=1, keepdim=True)
        sd = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        xn = (x - mu) / sd

        # Replicate pad last value by stride
        pad = xn[:, -1:].repeat(1, self.stride)
        xp = torch.cat([xn, pad], dim=1)  # [B, L + stride]
        patches = xp.unfold(dimension=1, size=self.patch_len, step=self.stride)  # [B, Np, P]

        z = self.in_drop(self.patch_proj(patches) + self.pos_emb)
        z = self.encoder(z)  # [B, Np, d_model]
        out = self.head(self.head_drop(z.reshape(z.size(0), -1)))  # [B, H]
        return out * sd + mu


def train_one(Xtr_g, Ytr_g, Xva_g, Yva_g, Xte_g, Yte_g, cfg, lr, seed, batch_size=256, max_epochs=60, patience=10):
    seed_everything(seed)
    model = PatchTST(
        seq_len=512,
        pred_len=Ytr_g.shape[1],
        patch_len=16,
        stride=8,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"],
        n_layers=cfg["n_layers"],
        dropout=cfg["dropout"],
        head_dropout=cfg["head_dropout"],
    ).cuda()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)

    n_tr = Xtr_g.shape[0]
    best_val = float("inf")
    best_ep = -1
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=Xtr_g.device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr_g[idx], Ytr_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            val_preds = []
            for i in range(0, Xva_g.shape[0], 1024):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    val_preds.append(model(Xva_g[i:i + 1024]).float())
            vp = torch.cat(val_preds, dim=0)
            vmse = float(F.mse_loss(vp, Yva_g).item())

        if vmse < best_val - 1e-7:
            best_val = vmse
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    with torch.inference_mode():
        te_preds = []
        for i in range(0, Xte_g.shape[0], 1024):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                te_preds.append(model(Xte_g[i:i + 1024]).float())
        tp = torch.cat(te_preds, dim=0)
        te_mse = float(F.mse_loss(tp, Yte_g).item())
        te_mae = float(F.l1_loss(tp, Yte_g).item())

    return {
        "val_mse": best_val,
        "test_mse": te_mse,
        "test_mae": te_mae,
        "best_epoch": best_ep,
        "n_params": sum(p.numel() for p in model.parameters()),
    }


def main():
    p = load_protocol()
    cfgs = {
        "small": {"d_model": 64, "n_heads": 4, "d_ff": 128, "n_layers": 2, "dropout": 0.3, "head_dropout": 0.1},
        "base":  {"d_model": 128, "n_heads": 16, "d_ff": 256, "n_layers": 3, "dropout": 0.2, "head_dropout": 0.0},
    }
    lrs = [1e-4, 3e-4, 1e-3]

    results = {}
    for task in ("samyang", "coal_fired_boiler"):
        t0 = time.time()
        subtask, ds, meta, kind = R.prepare_task(task, p)[0]
        assert kind == "forecasting"
        Xtr, Ytr = stack_fc(ds["train"])
        Xva, Yva = stack_fc(ds["val"])
        Xte, Yte = stack_fc(ds["test"])
        gt_check(subtask, Yte)

        bs = 128 if len(Xtr) < 5000 else 512
        Xtr_g, Ytr_g = torch.from_numpy(Xtr).cuda(), torch.from_numpy(Ytr).cuda()
        Xva_g, Yva_g = torch.from_numpy(Xva).cuda(), torch.from_numpy(Yva).cuda()
        Xte_g, Yte_g = torch.from_numpy(Xte).cuda(), torch.from_numpy(Yte).cuda()

        print(f"\n=== [{task}] n_train={len(Xtr)}, n_val={len(Xva)}, n_test={len(Xte)}, H={Yte.shape[1]}, bs={bs} ===", flush=True)
        trials = []
        best_trial = None
        for cname, cfg in cfgs.items():
            for lr in lrs:
                r = train_one(Xtr_g, Ytr_g, Xva_g, Yva_g, Xte_g, Yte_g, cfg, lr, seed=42, batch_size=bs)
                rec = {"cfg_name": cname, "lr": lr, **r}
                trials.append(rec)
                print(f"  [tune s42] {cname:5s} lr={lr:.0e} | val_mse={r['val_mse']:.5f} | test_mse={r['test_mse']:.5f} | ep={r['best_epoch']}", flush=True)
                if best_trial is None or r["val_mse"] < best_trial["val_mse"]:
                    best_trial = rec

        sel_cfg = cfgs[best_trial["cfg_name"]]
        sel_lr = best_trial["lr"]
        print(f"  >>> Selected on val: cfg={best_trial['cfg_name']}, lr={sel_lr:.0e} (val_mse={best_trial['val_mse']:.5f})", flush=True)

        seed_runs = []
        for s in SEEDS:
            if s == 42:
                r = {k: best_trial[k] for k in ("val_mse", "test_mse", "test_mae", "best_epoch", "n_params")}
            else:
                r = train_one(Xtr_g, Ytr_g, Xva_g, Yva_g, Xte_g, Yte_g, sel_cfg, sel_lr, seed=s, batch_size=bs)
            seed_runs.append({"seed": s, **r})
            print(f"    [seed {s}] val_mse={r['val_mse']:.5f} | test_mse={r['test_mse']:.5f} | test_mae={r['test_mae']:.5f} | ep={r['best_epoch']}", flush=True)

        mses = [x["test_mse"] for x in seed_runs]
        maes = [x["test_mae"] for x in seed_runs]
        results[task] = {
            "horizon": int(Yte.shape[1]),
            "n_train": int(len(Xtr)),
            "n_val": int(len(Xva)),
            "n_test": int(len(Xte)),
            "gt_verified": True,
            "selected_cfg": best_trial["cfg_name"],
            "selected_cfg_dict": sel_cfg,
            "selected_lr": sel_lr,
            "n_params": int(best_trial["n_params"]),
            "test_mse_mean": float(np.mean(mses)),
            "test_mse_sd": float(np.std(mses, ddof=1)),
            "test_mae_mean": float(np.mean(maes)),
            "test_mae_sd": float(np.std(maes, ddof=1)),
            "seed_runs": seed_runs,
            "tuning_trials": trials,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"  *** {task} PatchTST (5 seeds): MSE = {results[task]['test_mse_mean']:.4f} ± {results[task]['test_mse_sd']:.4f} | MAE = {results[task]['test_mae_mean']:.4f} ± {results[task]['test_mae_sd']:.4f} ({results[task]['seconds']}s) ***", flush=True)

    atomic_json(OUT_JSON, results)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
