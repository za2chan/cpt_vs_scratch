#!/usr/bin/env python3
"""Train HuggingFace PatchTSTForRegression on McMaster Battery SOC (3-cell LOCO):
  - Exact same fit/val/test partitions (part_fold_{c}) and cell_macro_mae metric as
    final_retrain_v3_eval and rq0_domain_gap_eval/scripts/10_mfg_baselines.py.
  - Evaluates BOTH:
      1) scaling='std'  (HF PatchTST default instance normalization)
      2) scaling=None   (preserves fit-standardized voltage/current level, crucial for SOC)
  - 3 seeds (42, 43, 44) per cell after val-only HP tuning on seed 42.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import PatchTSTConfig, PatchTSTForRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PRJ, RES, V3E, atomic_json  # noqa: E402

CELLS = ["m1000", "m448-N", "m80"]
SEEDS = [42, 43, 44]
OUT_JSON = RES / "patchtst_mfg_reg.json"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_reg_model(cfg, scaling="std"):
    pcfg = PatchTSTConfig(
        num_input_channels=2,
        context_length=512,
        patch_length=16,
        patch_stride=8,
        num_hidden_layers=cfg["n_layers"],
        d_model=cfg["d_model"],
        num_attention_heads=cfg["n_heads"],
        ffn_dim=cfg["d_ff"],
        num_targets=1,
        pooling_type="mean",
        scaling=scaling,
        loss="mse",
        attention_dropout=cfg["dropout"],
        ff_dropout=cfg["dropout"],
        positional_dropout=cfg["dropout"],
        head_dropout=cfg["head_dropout"],
        norm_type="batchnorm",
        pre_norm=True,
    )
    return PatchTSTForRegression(pcfg).cuda()


def train_reg_fold(Xfi_g, yfi_g, Xvi_g, yvi_np, Xti_g, yti_np, y_mu, y_sd, cfg, lr, seed,
                   scaling="std", batch_size=512, max_epochs=35, patience=6):
    seed_everything(seed)
    model = build_reg_model(cfg, scaling=scaling)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)

    n_tr = Xfi_g.shape[0]
    best_val_mae = float("inf")
    best_ep = -1
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=Xfi_g.device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xfi_g[idx], yfi_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(past_values=xb, target_values=yb)
                loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            vp = []
            for i in range(0, Xvi_g.shape[0], 512):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(past_values=Xvi_g[i:i + 512]).regression_outputs
                vp.append(pred.float().squeeze(-1).cpu().numpy())
            vp = np.concatenate(vp) * y_sd + y_mu
            vmae = float(np.mean(np.abs(vp - yvi_np)))

        if vmae < best_val_mae - 1e-5:
            best_val_mae = vmae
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
        tp = []
        for i in range(0, Xti_g.shape[0], 512):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(past_values=Xti_g[i:i + 512]).regression_outputs
            tp.append(pred.float().squeeze(-1).cpu().numpy())
        tp = np.concatenate(tp) * y_sd + y_mu
        tmae = float(np.mean(np.abs(tp - yti_np)))
        trmse = float(np.sqrt(np.mean((tp - yti_np) ** 2)))

    return {
        "val_mae": best_val_mae,
        "test_mae": tmae,
        "test_rmse": trmse,
        "best_epoch": int(best_ep),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def run_variant(W, Xv, Xi, s_all, ref_n, cfgs, lrs, scaling):
    t0 = time.time()
    tag = f"mcmaster_scaling_{scaling}"
    print(f"\n=== [{tag}] 3-cell LOCO, scaling={scaling} ===", flush=True)

    # Precompute fit-standardized fold tensors
    folds = {}
    for c in CELLS:
        part = W[f"part_fold_{c}"].to_numpy()
        fi = np.nonzero(part == "fit")[0]
        vi = np.nonzero(part == "val")[0]
        ti = np.nonzero(part == "test")[0]
        assert len(ti) == int(ref_n[c]), (c, len(ti), ref_n[c])

        # Standardize voltage & current channels using fit statistics (no leakage)
        v_mu, v_sd = float(Xv[fi].mean()), float(Xv[fi].std())
        i_mu, i_sd = float(Xi[fi].mean()), float(Xi[fi].std())
        Xn = np.stack([(Xv - v_mu) / v_sd, (Xi - i_mu) / i_sd], axis=-1).astype(np.float32)  # [N, 512, 2]
        y_mu, y_sd = float(s_all[fi].mean()), float(s_all[fi].std())
        yn = ((s_all - y_mu) / y_sd).astype(np.float32)[:, None]

        folds[c] = (
            torch.from_numpy(Xn[fi]).cuda(),
            torch.from_numpy(yn[fi]).cuda(),
            torch.from_numpy(Xn[vi]).cuda(),
            s_all[vi],
            torch.from_numpy(Xn[ti]).cuda(),
            s_all[ti],
            y_mu, y_sd, len(ti),
        )

    # Tune (cfg, lr) globally by 3-cell mean val_mae on seed 42
    trials = []
    best_trial = None
    for cname, lr in [("small", 3e-4), ("small", 1e-3), ("base", 3e-4)]:
        cfg = cfgs[cname]
        cell_res = {}
        for c in CELLS:
            Xfi_g, yfi_g, Xvi_g, yvi_np, Xti_g, yti_np, y_mu, y_sd, _ = folds[c]
            cell_res[c] = train_reg_fold(Xfi_g, yfi_g, Xvi_g, yvi_np, Xti_g, yti_np, y_mu, y_sd, cfg, lr, seed=42, scaling=scaling)
        v_macro = float(np.mean([cell_res[c]["val_mae"] for c in CELLS]))
        t_macro = float(np.mean([cell_res[c]["test_mae"] for c in CELLS]))
        rec = {"cfg_name": cname, "lr": lr, "val_macro_mae": v_macro, "test_macro_mae": t_macro, "cells": cell_res}
        trials.append(rec)
        print(f"  [tune s42] {cname:5s} lr={lr:.0e} | val_macro_mae={v_macro:.4f} | test_macro_mae={t_macro:.4f}", flush=True)
        if best_trial is None or v_macro < best_trial["val_macro_mae"]:
            best_trial = rec

    sel_cfg = cfgs[best_trial["cfg_name"]]
    sel_lr = best_trial["lr"]
    print(f"  >>> Selected on val: cfg={best_trial['cfg_name']}, lr={sel_lr:.0e} (val_macro_mae={best_trial['val_macro_mae']:.4f})", flush=True)

    seed_runs = []
    for s in SEEDS:
        if s == 42:
            c_res = best_trial["cells"]
        else:
            c_res = {}
            for c in CELLS:
                Xfi_g, yfi_g, Xvi_g, yvi_np, Xti_g, yti_np, y_mu, y_sd, _ = folds[c]
                c_res[c] = train_reg_fold(Xfi_g, yfi_g, Xvi_g, yvi_np, Xti_g, yti_np, y_mu, y_sd, sel_cfg, sel_lr, seed=s, scaling=scaling)
        macro_mae = float(np.mean([c_res[c]["test_mae"] for c in CELLS]))
        seed_runs.append({"seed": s, "cell_macro_mae": macro_mae, "cells": c_res})
        c_str = ", ".join(f"{c}:{c_res[c]['test_mae']:.3f}" for c in CELLS)
        print(f"    [seed {s}] cell_macro_mae={macro_mae:.4f} ({c_str})", flush=True)

    maes = [x["cell_macro_mae"] for x in seed_runs]
    per_cell_mean = {c: float(np.mean([x["cells"][c]["test_mae"] for x in seed_runs])) for c in CELLS}
    res = {
        "task": "mcmaster",
        "scaling": scaling,
        "gt_verified": True,
        "selected_cfg": best_trial["cfg_name"],
        "selected_lr": sel_lr,
        "n_params": int(best_trial["cells"][CELLS[0]]["n_params"]),
        "cell_macro_mae_mean": float(np.mean(maes)),
        "cell_macro_mae_sd": float(np.std(maes, ddof=1)),
        "per_cell_mae_mean": per_cell_mean,
        "seed_runs": seed_runs,
        "tuning_trials": trials,
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  *** {tag} PatchTST (3 seeds): cell_macro_mae = {res['cell_macro_mae_mean']:.4f} ± {res['cell_macro_mae_sd']:.4f} ({res['seconds']}s) ***", flush=True)
    return res


def main():
    mc = PRJ / "final_encoder_evaluation/task_data/mcmaster"
    W = pd.read_csv(mc / "units.csv")
    tj = json.loads((mc / "task.json").read_text())
    Xv = np.load(tj["Xv"]).astype(np.float64)
    Xi = np.load(tj["Xi"]).astype(np.float64)
    s_all = W.soc_pct.to_numpy(dtype=np.float64)
    ref = pd.read_csv(V3E / "results/mcmaster/vanilla_large/per_group_metrics.csv").set_index("cell_id")
    ref_n = {c: int(ref.loc[c, "n"]) for c in CELLS}

    cfgs = {
        "small": {"d_model": 64,  "n_heads": 4, "d_ff": 128, "n_layers": 2, "dropout": 0.2, "head_dropout": 0.1},
        "base":  {"d_model": 128, "n_heads": 8, "d_ff": 256, "n_layers": 3, "dropout": 0.2, "head_dropout": 0.1},
    }
    lrs = [1e-4, 3e-4, 1e-3]

    results = {
        "mcmaster_scaling_std": run_variant(W, Xv, Xi, s_all, ref_n, cfgs, lrs, scaling="std"),
        "mcmaster_scaling_None": run_variant(W, Xv, Xi, s_all, ref_n, cfgs, lrs, scaling=None),
    }
    atomic_json(OUT_JSON, results)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
