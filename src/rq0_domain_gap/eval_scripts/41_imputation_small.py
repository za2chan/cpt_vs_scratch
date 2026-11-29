#!/usr/bin/env python3
"""Zero-shot masked reconstruction (imputation) for MOMENT-1-small models on existing data/imputation/ windows.

Uses the exact same windows, masks, baselines, and se_batch forward/loss as scripts/40_imputation.py.
Never rebuilds data/imputation/.

Usage:
  python scripts/41_imputation_small.py [run [LABEL..]]
  python scripts/41_imputation_small.py summary
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RES, PRJ, GEN  # noqa: E402

D = DATA / "imputation"
OUT = RES / "imputation"
PL = 8
HF_REV_SMALL = "411e288267f82cce86296dbe4d6c8bc533cc162f"
TASKS = [
    "tep",
    "sk_chemical",
    "hydraulic_system",
    "samyang",
    "coal_fired_boiler",
    "mcmaster",
    "turning_chatter",
] + GEN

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


def load_small_model(label):
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline

    snap = snapshot_download(
        "AutonLab/MOMENT-1-small", revision=HF_REV_SMALL, local_files_only=True
    )
    torch.manual_seed(0)
    model = MOMENTPipeline.from_pretrained(
        snap,
        model_kwargs={
            "task_name": "reconstruction",
            "freeze_encoder": True,
            "freeze_embedder": True,
            "freeze_head": True,
        },
    )
    model.init()
    ckpt_path = SMALL_MODELS[label]
    if ckpt_path != "vanilla":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "model_state_dict" in ck:
            st = ck["model_state_dict"]
        elif isinstance(ck, dict) and "state_dict" in ck:
            st = ck["state_dict"]
        else:
            st = ck
        res = model.load_state_dict(st, strict=True)
        assert not res.missing_keys and not res.unexpected_keys
    model.eval().requires_grad_(False).cuda()
    if hasattr(model.encoder, "gradient_checkpointing_disable"):
        model.encoder.gradient_checkpointing_disable()
    return model


@torch.no_grad()
def se_batch(model, x, im, pm):
    """100% identical to scripts/40_imputation.py se_batch."""
    x = x.unsqueeze(1)
    w = im.unsqueeze(1).float()
    n = w.sum(-1, keepdim=True).clamp(min=1.0)
    mean = (x * w).sum(-1, keepdim=True) / n
    std = (((x - mean) ** 2 * w).sum(-1, keepdim=True) / n).sqrt().clamp(min=1e-8)
    xn = (x - mean) / std * w
    seq_mask = pm.float().repeat_interleave(PL, dim=1)
    target = (1 - seq_mask) * im
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x_enc=xn, input_mask=im, mask=seq_mask)
    sq = (out.reconstruction.float() - xn) ** 2 * target.unsqueeze(1)
    return sq.sum(dim=(1, 2)).double().cpu().numpy(), target.sum(-1).double().cpu().numpy()


def run(labels):
    OUT.mkdir(parents=True, exist_ok=True)
    for label in labels:
        assert label in SMALL_MODELS, f"Unknown label: {label}"
        f = OUT / f"{label}.npz"
        if f.exists():
            print("SKIP", label, flush=True)
            continue
        t0 = time.time()
        model = load_small_model(label)
        res = {}
        for task in TASKS:
            X = torch.from_numpy(np.load(D / f"{task}_X.npy"))
            obs = np.load(D / f"{task}_obs.npy")
            pm = torch.from_numpy(np.load(D / f"{task}_mask.npy"))
            L = X.shape[1]
            im = torch.from_numpy(
                (np.arange(L)[None] >= (L - obs)[:, None]).astype(np.int64)
            )
            base = np.load(D / f"{task}_base_se.npz")
            se, cnt = [], []
            for j in range(0, len(X), 2048):
                a, b = se_batch(
                    model,
                    X[j : j + 2048].cuda(),
                    im[j : j + 2048].cuda(),
                    pm[j : j + 2048].cuda(),
                )
                se.append(a)
                cnt.append(b)
            se, cnt = np.concatenate(se), np.concatenate(cnt)
            assert np.isfinite(se).all() and np.allclose(cnt, base["count"]), task
            res[task] = se
            print(
                f"  {label} {task}: masked MSE {se.sum()/cnt.sum():.4f} "
                f"(mean {base['mean'].sum()/cnt.sum():.4f}, "
                f"linear {base['linear'].sum()/cnt.sum():.4f})",
                flush=True,
            )
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, **res)
        tmp.rename(f)
        print(f"DONE {label} {time.time()-t0:.1f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def cluster_boot(diff_num, cnt, groups, n=2000, seed=0):
    g = pd.factorize(groups)[0]
    G = g.max() + 1
    num = np.bincount(g, diff_num, G)
    den = np.bincount(g, cnt, G)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (n, G))
    est = num[idx].sum(1) / den[idx].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def summary():
    all_models = [
        "vanilla_small",
        "v3_small",
        "a1_small_64k",
        "vanilla_large",
        "v3_large",
    ]
    loaded = {m: np.load(OUT / f"{m}.npz") for m in all_models if (OUT / f"{m}.npz").exists()}
    rows = []
    for task in TASKS:
        b = np.load(D / f"{task}_base_se.npz")
        cnt = b["count"]
        meta = pd.read_csv(D / f"{task}_meta.csv")
        grp = meta.group.astype(str).to_numpy()
        dom = "general" if task in GEN else "manufacturing"
        row = {
            "domain": dom,
            "task": task,
            "mean": float(b["mean"].sum() / cnt.sum()),
            "linear": float(b["linear"].sum() / cnt.sum()),
        }
        row["best_simple"] = min(row["mean"], row["linear"])
        for m, npz in loaded.items():
            row[m] = float(npz[task].sum() / cnt.sum())
        if "vanilla_small" in loaded:
            for m in ("v3_small", "a1_small_64k"):
                if m in loaded:
                    d = loaded[m][task] - loaded["vanilla_small"][task]
                    lo, hi = cluster_boot(d, cnt, grp)
                    row[f"delta_{m}"] = float(d.sum() / cnt.sum())
                    row[f"ci_lo_{m}"] = lo
                    row[f"ci_hi_{m}"] = hi
        rows.append(row)
        if task == "mcmaster":
            for ch in ("v", "i"):
                k = (meta.channel == ch).to_numpy()
                ch_vals = {
                    "mean": float(b["mean"][k].sum() / cnt[k].sum()),
                    "linear": float(b["linear"][k].sum() / cnt[k].sum()),
                    **{m: float(npz[task][k].sum() / cnt[k].sum()) for m, npz in loaded.items()},
                }
                print(f"McMaster [{ch}]: " + ", ".join(f"{k}={v:.4f}" for k, v in ch_vals.items()))

    df = pd.DataFrame(rows)
    print("\n=== Per-Task Masked MSE ===")
    cols = ["domain", "task", "mean", "linear"] + [m for m in all_models if m in loaded]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Delta vs vanilla_small [95% cluster-boot CI] ===")
    for _, r in df.iterrows():
        parts = [f"{r['task']:18s}"]
        for m in ("v3_small", "a1_small_64k"):
            if f"delta_{m}" in r:
                rel = 100.0 * (r["vanilla_small"] - r[m]) / r["vanilla_small"]
                parts.append(
                    f"{m}: {r[f'delta_{m}']:+.4f} [{r[f'ci_lo_{m}']:+.4f}, {r[f'ci_hi_{m}']:+.4f}] ({rel:+.1f}%)"
                )
        print(" | ".join(parts))

    print("\n=== Geometric Mean Summaries (excl. sk_chemical) ===")
    dfx = df[df.task != "sk_chemical"]
    for dom, label in [("manufacturing", "Manufacturing (6)"), ("general", "General (3)")]:
        sub = dfx[dfx.domain == dom]
        print(f"\n[{label}]")
        for m in all_models:
            if m not in loaded:
                continue
            gm_mse = float(np.exp(np.mean(np.log(sub[m]))))
            gm_vs_best = float(np.exp(np.mean(np.log(sub[m] / sub["best_simple"]))))
            gm_vs_mean = float(np.exp(np.mean(np.log(sub[m] / sub["mean"]))))
            extra = ""
            if m in ("v3_small", "a1_small_64k") and "vanilla_small" in loaded:
                gm_vs_vs = float(np.exp(np.mean(np.log(sub[m] / sub["vanilla_small"]))))
                extra = f" | geomean(model/vanilla_small)={gm_vs_vs:.4f} ({(1-gm_vs_vs)*100:+.1f}%)"
            elif m == "v3_large" and "vanilla_large" in loaded:
                gm_vs_vl = float(np.exp(np.mean(np.log(sub[m] / sub["vanilla_large"]))))
                extra = f" | geomean(model/vanilla_large)={gm_vs_vl:.4f} ({(1-gm_vs_vl)*100:+.1f}%)"
            print(
                f"  {m:14s}: geomean_MSE={gm_mse:.4f} | geomean(model/best_simple)={gm_vs_best:.4f} "
                f"| geomean(model/mean)={gm_vs_mean:.4f}{extra}"
            )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
    else:
        args = sys.argv[2:] if (len(sys.argv) > 1 and sys.argv[1] == "run") else sys.argv[1:]
        run(args or list(SMALL_MODELS))
        summary()
