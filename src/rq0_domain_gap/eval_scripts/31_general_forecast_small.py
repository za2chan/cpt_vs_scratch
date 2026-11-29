#!/usr/bin/env python3
"""General-domain long-horizon forecasting Linear Probe (ETTh1, weather, exchange_rate) for MOMENT-1-small 3 models.

Uses the exact same Autoformer splits, StandardScaler, subsampling, Table-7 tuning grid, 5 head seeds,
and GPUDataset/GPULoader as scripts/30_general_forecast.py.

Usage:
  python scripts/31_general_forecast_small.py probe [LABEL|all] [DS]
  python scripts/31_general_forecast_small.py summary
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GEN, HEAD_SEEDS, PRJ, RES, atomic_json, load_protocol  # noqa: E402

HF_REV_SMALL = "411e288267f82cce86296dbe4d6c8bc533cc162f"
SMALL_MODELS = {
    "vanilla_small": "vanilla",
    "v3_small": str(
        PRJ
        / "final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_small/checkpoint_moment_joint_final.pth"
    ),
    "a1_small_64k": str(
        PRJ / "cpt_vs_scratch/train/runs/main/A1_s0_lr1e-3/models/model_N064000.pth"
    ),
}
OUT = RES / "general_forecast"


def _load_gf():
    spec = importlib.util.spec_from_file_location(
        "gf", str(Path(__file__).resolve().parent / "30_general_forecast.py")
    )
    gf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gf)
    return gf


def load_small_protocol():
    p = load_protocol()
    p["size"] = "small"
    p["hf_revision"] = HF_REV_SMALL
    return p


def probe(label, ds):
    import probe_lib as PL
    import run_eval_tuned as R

    gf = _load_gf()
    f_out = OUT / f"{ds}__{label}.json"
    if f_out.exists():
        print("SKIP", f_out, flush=True)
        return
    p = load_small_protocol()
    ckpt = SMALL_MODELS[label]
    prov = R.model_provenance(p, ckpt)
    z, org, sub, meta = gf.load(ds)
    t0 = time.time()
    model = R.load_encoder(p, ckpt)
    D = {}
    for s in ("train", "val"):
        X, Y, _ = gf.windows(z, sub[s])
        x, m, sd = gf.encode(model, X)
        D[s] = PL.GPUDataset(
            {"x": x, "y": torch.from_numpy(Y[:, None, :]).cuda(), "mean": m, "std": sd}
        )
        print(f"  {ds}/{label} {s}: {tuple(x.shape)} features", flush=True)
    ext_sec = time.time() - t0
    t1 = time.time()
    tuning, heads = PL.tune_and_fit(
        D, p, "forecasting", gf.H, HEAD_SEEDS, log=lambda s: print(s, flush=True)
    )
    fit_sec = time.time() - t1
    del D
    torch.cuda.empty_cache()

    Xte, Yte, ch = gf.windows(z, org["test"])
    se = {s: [] for s in heads}
    ae = {s: [] for s in heads}
    for i in range(0, len(Xte), 8192):
        x, m, sd = gf.encode(model, Xte[i : i + 8192])
        y = torch.from_numpy(Yte[i : i + 8192][:, None, :]).cuda()
        for s, (head, _, _) in heads.items():
            pr = PL.predict(head, x, m, sd)
            se[s].append(((pr - y) ** 2).mean((1, 2)).double().cpu().numpy())
            ae[s].append((pr - y).abs().mean((1, 2)).double().cpu().numpy())
    perwin = {f"seed_{s}": np.concatenate(v) for s, v in se.items()}
    seeds = {
        s: {
            "mse": float(perwin[f"seed_{s}"].mean()),
            "mae": float(np.concatenate(ae[s]).mean()),
            "best_epoch": heads[s][1]["best_epoch"],
            "val_mse": -heads[s][1]["val_score"],
        }
        for s in heads
    }
    mses = np.array([v["mse"] for v in seeds.values()])
    tuning["trials"] = [
        {k: v for k, v in t.items() if k != "history"} | {"history": t["history"]}
        for t in tuning["trials"]
    ]
    res = {
        "dataset": ds,
        "label": label,
        "provenance": prov,
        "meta": meta,
        "seeds": seeds,
        "mse_mean": float(mses.mean()),
        "mse_sd": float(mses.std(ddof=1)),
        "mae_mean": float(np.mean([v["mae"] for v in seeds.values()])),
        "selected_lr": tuning["selected_lr"],
        "selected_batch_size": tuning["selected_batch_size"],
        "selected_lr_at_grid_edge": tuning["selected_lr_at_grid_edge"],
        "per_channel_mse_seedmean": [
            float(np.mean([perwin[k][ch == c].mean() for k in perwin]))
            for c in range(z.shape[1])
        ],
        "extract_seconds_trainval": ext_sec,
        "fit_seconds": fit_sec,
        "total_seconds": time.time() - t0,
    }
    atomic_json(OUT / f"{ds}__{label}__tuning.json", tuning)
    np.savez(OUT / f"{ds}__{label}__perwin.npz", channel=ch, **perwin)
    atomic_json(f_out, res)
    print(
        f"DONE {ds}/{label}: test MSE {res['mse_mean']:.4f} ± {res['mse_sd']:.4f} "
        f"(lr {res['selected_lr']}, bs {res['selected_batch_size']}) {res['total_seconds']/60:.1f} min",
        flush=True,
    )
    del model, heads
    torch.cuda.empty_cache()


def tci(v):
    v = np.asarray(v, float)
    m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def seed_mses(ds, label):
    d = json.loads((OUT / f"{ds}__{label}.json").read_text())
    return np.array([d["seeds"][str(s)]["mse"] for s in HEAD_SEEDS]), d


def summary():
    models = ["vanilla_small", "v3_small", "a1_small_64k", "vanilla_large", "v3_large"]
    print("=== General Forecasting LP (Test MSE, mean ± SD across 5 seeds) ===")
    ratios_best = {m: [] for m in models}
    ratios_vs = {m: [] for m in ("v3_small", "a1_small_64k")}
    for ds in GEN:
        b = json.loads((OUT / f"{ds}__baselines.json").read_text())
        best_simple = min(b["naive"]["mse"], b["seasonal_naive"]["mse"], b["raw_linear"]["mse"])
        parts = [f"{ds:14s} | best_simple={best_simple:.4f}"]
        arrs = {}
        for m in models:
            f = OUT / f"{ds}__{m}.json"
            if f.exists():
                v, d = seed_mses(ds, m)
                arrs[m] = v
                ratios_best[m].append(v.mean() / best_simple)
                parts.append(f"{m}={v.mean():.4f}±{v.std(ddof=1):.4f} (lr={d['selected_lr']:g},bs={d['selected_batch_size']})")
        print(" | ".join(parts))
        if "vanilla_small" in arrs:
            for m in ("v3_small", "a1_small_64k"):
                if m in arrs:
                    ratios_vs[m].append(arrs[m].mean() / arrs["vanilla_small"].mean())
                    dm, lo, hi = tci(arrs[m] - arrs["vanilla_small"])
                    rel = 100.0 * (arrs["vanilla_small"].mean() - arrs[m].mean()) / arrs["vanilla_small"].mean()
                    vd = "WIN" if hi < 0 else ("LOSS" if lo > 0 else "TIE/NS")
                    print(f"    {m:13s} - vanilla_small: {dm:+.4f} [{lo:+.4f}, {hi:+.4f}] ({rel:+.1f}%) {vd}")
            if "v3_small" in arrs and "a1_small_64k" in arrs:
                dm, lo, hi = tci(arrs["a1_small_64k"] - arrs["v3_small"])
                rel = 100.0 * (arrs["v3_small"].mean() - arrs["a1_small_64k"].mean()) / arrs["v3_small"].mean()
                vd = "WIN" if hi < 0 else ("LOSS" if lo > 0 else "TIE/NS")
                print(f"    a1_small_64k  - v3_small     : {dm:+.4f} [{lo:+.4f}, {hi:+.4f}] ({rel:+.1f}%) {vd}")

    print("\n=== Geometric Mean Ratios (General 3) ===")
    for m in models:
        if len(ratios_best[m]) == len(GEN):
            gm_best = float(np.exp(np.mean(np.log(ratios_best[m]))))
            extra = ""
            if m in ratios_vs and len(ratios_vs[m]) == len(GEN):
                gm_vs = float(np.exp(np.mean(np.log(ratios_vs[m]))))
                extra = f" | geomean(model/vanilla_small)={gm_vs:.4f} ({(1-gm_vs)*100:+.1f}%)"
            print(f"  {m:14s}: geomean(model/best_simple)={gm_best:.4f}{extra}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "summary":
        summary()
    elif cmd == "probe":
        labels = [sys.argv[2]] if len(sys.argv) > 2 and sys.argv[2] != "all" else list(SMALL_MODELS)
        dss = [sys.argv[3]] if len(sys.argv) > 3 else GEN
        for lab in labels:
            for d in dss:
                probe(lab, d)
        if len(labels) == len(SMALL_MODELS) and len(dss) == len(GEN):
            summary()
    else:
        raise SystemExit(f"Unknown command: {cmd}")
