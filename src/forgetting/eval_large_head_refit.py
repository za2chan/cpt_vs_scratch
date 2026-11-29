#!/usr/bin/env python3
"""Option B for MOMENT-1-Large: Frozen-Encoder Closed-Form Linear Reconstruction Head-Refit Probe,
plus direct Small vs Large representation-level forgetting comparison.

Evaluates all discovered MOMENT-1-Large s0 checkpoints (20 total: vanilla_large N=0,
CPT lr=1e-5 2k..64k, CPT lr=3e-4 2k..64k, Scratch lr=3e-4 2k..128k) with:
  1. Freeze the entire model (normalizer, tokenizer, patch_embedding, T5 encoder).
  2. Fit ONLY PretrainHead Linear(1024 -> 8) via exact closed-form weighted Ridge regression
     on a fixed 160,000-window subset of pile_official_seq512 TRAIN split (95% fit = 152,000 win
     ~= 2.89M masked patches -> 2,800:1 overdetermined; 5% internal-val = 8,000 win for ridge lambda).
  3. Install solved (W, b) into model.head.linear and evaluate with exact se_batch on
     Pile val (33,997 windows, 4 sources) + General 3 (ETTh1, weather, exchange_rate).
  4. Overlap NFS checkpoint loading via a 1-worker background CPU prefetch thread so GPU stays busy.
  5. Plot both Large-only 3x3 forgetting curves and Small vs Large direct comparison curves.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PRJ = Path("/mnt/workspace/jaechan_lee/project")
CPT = PRJ / "cpt_vs_scratch"
LARGE_RUNS = CPT / "large_cpt_64k" / "runs"
OUT = HERE / "results_large_head_refit"
PER_CKPT = OUT / "per_ckpt"

PILE_CACHE = PRJ / "manufacturing_adaptation_strategy/cache/pile_official_seq512"
RQ0_DATA = PRJ / "rq0_domain_gap_eval/data/imputation"
LARGE_BASE = CPT / "large_cpt_64k/results/imputation_forgetting/baselines.json"
SMALL_HR_SUM = HERE / "results_small_head_refit/summary_small_head_refit.csv"

HF_REV_LARGE = "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc"
GEN_TASKS = ["ETTh1", "weather", "exchange_rate"]
PL = 8
D_MODEL = 1024
BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
RIDGE_LAMBDAS = [1e-2, 1e0, 1e2, 1e4]
FIT_SEED = 20261128

sys.path.insert(0, str(CPT / "large_cpt_64k"))
sys.path.insert(0, str(CPT / "train"))
from data import ValStream, WindowCache, input_mask, patch_mask, read_rows  # noqa: E402
from fast_t5 import patch_t5_fast  # noqa: E402


def discover_checkpoints():
    entries = [
        dict(label="vanilla_large", arm="vanilla", lr="0", seed=0, N=0, path="vanilla")
    ]
    for lr, arm_name, run_main, run_early in [
        ("1e-5", "cpt_lr1e-5", "large_cpt_lr1e-5_s0", "large_cpt_lr1e-5_s0_early"),
        ("3e-4", "cpt_lr3e-4", "large_cpt_lr3e-4_s0", "large_cpt_lr3e-4_s0_early"),
    ]:
        for n in BUDGETS:
            p_m = LARGE_RUNS / run_main / "models" / f"model_N{n:06d}.pth"
            p_e = LARGE_RUNS / run_early / "models" / f"model_N{n:06d}.pth"
            p = p_m if p_m.exists() else (p_e if p_e.exists() else None)
            if p is not None:
                entries.append(
                    dict(label=f"large_cpt_lr{lr}_s0_N{n}", arm=arm_name, lr=lr, seed=0, N=n, path=str(p))
                )
    for n in BUDGETS:
        p = LARGE_RUNS / "large_scratch_lr3e-4_s0" / "models" / f"model_N{n:06d}.pth"
        if p.exists():
            entries.append(
                dict(label=f"large_scratch_lr3e-4_s0_N{n}", arm="scratch_lr3e-4", lr="3e-4", seed=0, N=n, path=str(p))
            )
    return entries


def pile_source_labels(n_val: int) -> np.ndarray:
    dc = json.loads((PILE_CACHE / "domain_counts.json").read_text())
    lab = np.concatenate(
        [np.full(v["val_windows"], k.split("/")[0], dtype=object) for k, v in dc.items()]
    )
    assert len(lab) == n_val, (len(lab), n_val)
    return lab


def load_all_data_to_gpu(device: torch.device, n_train_sub: int = 160000):
    """Preload Pile train subset (160k win -> 95% fit / 5% iv) + Pile val + General 3 onto GPU."""
    t0 = time.time()
    cache = WindowCache(PILE_CACHE)

    n_tr = cache.n_train
    n_use = min(n_train_sub, n_tr)
    sel = np.sort(
        np.random.default_rng(np.random.SeedSequence([FIT_SEED, 10])).choice(n_tr, size=n_use, replace=False)
    )
    X_tr = read_rows(cache.windows("train"), sel)
    obs_tr = cache.observed["train"][sel].copy()
    im_tr = input_mask(obs_tr).astype(np.int64)
    pm_tr = patch_mask(obs_tr.astype(np.int64), np.random.default_rng(np.random.SeedSequence([FIT_SEED, 11])))

    perm = np.random.default_rng(np.random.SeedSequence([FIT_SEED, 12])).permutation(n_use)
    n_iv = int(round(n_use * 0.05))
    iv_idx = np.sort(perm[:n_iv])
    fit_idx = np.sort(perm[n_iv:])

    pile_fit = (
        torch.from_numpy(X_tr[fit_idx]).to(device, non_blocking=True),
        torch.from_numpy(im_tr[fit_idx]).to(device, non_blocking=True),
        torch.from_numpy(pm_tr[fit_idx]).to(device, non_blocking=True),
    )
    pile_iv = (
        torch.from_numpy(X_tr[iv_idx]).to(device, non_blocking=True),
        torch.from_numpy(im_tr[iv_idx]).to(device, non_blocking=True),
        torch.from_numpy(pm_tr[iv_idx]).to(device, non_blocking=True),
    )
    del X_tr, im_tr, pm_tr

    # Pile val (exact ValStream(cache, 2048) masks matching 07_eval_pile.py)
    eval_ds = {}
    vs = ValStream(cache, 2048)
    xs, ims, pms = [], [], []
    for b in range(len(vs)):
        batch = vs[b]
        xs.append(batch["x"])
        ims.append(batch["input_mask"].long())
        pms.append(batch["patch_mask"])
    eval_ds["pile"] = (
        torch.cat(xs, dim=0).to(device, non_blocking=True),
        torch.cat(ims, dim=0).to(device, non_blocking=True),
        torch.cat(pms, dim=0).to(device, non_blocking=True),
        None,
    )

    for task in GEN_TASKS:
        X = torch.from_numpy(np.load(RQ0_DATA / f"{task}_X.npy"))
        obs = np.load(RQ0_DATA / f"{task}_obs.npy")
        pm = torch.from_numpy(np.load(RQ0_DATA / f"{task}_mask.npy"))
        L = X.shape[1]
        im = torch.from_numpy((np.arange(L)[None] >= (L - obs)[:, None]).astype(np.int64))
        base = np.load(RQ0_DATA / f"{task}_base_se.npz")
        eval_ds[task] = (
            X.to(device, non_blocking=True),
            im.to(device, non_blocking=True),
            pm.to(device, non_blocking=True),
            base["count"].copy(),
        )

    torch.cuda.synchronize()
    print(
        f"[data] Preloaded Pile train (fit={len(fit_idx):,}, iv={len(iv_idx):,}) + "
        f"eval (pile={len(eval_ds['pile'][0]):,}, "
        + ", ".join(f"{t}={len(eval_ds[t][0]):,}" for t in GEN_TASKS)
        + f") to GPU in {time.time() - t0:.1f}s",
        flush=True,
    )
    return pile_fit, pile_iv, eval_ds


def build_fast_large_skeleton(device: torch.device, use_compile: bool = True):
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline

    t0 = time.time()
    snap = snapshot_download("AutonLab/MOMENT-1-large", revision=HF_REV_LARGE, local_files_only=True)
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
    model.eval().requires_grad_(False).to(device)
    if hasattr(model.encoder, "gradient_checkpointing_disable"):
        model.encoder.gradient_checkpointing_disable()

    vanilla_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    counts = patch_t5_fast(model.encoder)
    raw_encoder = model.encoder
    compiled_encoder = torch.compile(raw_encoder, dynamic=True) if use_compile else raw_encoder
    model.encoder = compiled_encoder
    print(
        f"[model] Built MOMENT-1-Large skeleton (FastT5={counts}, compile={use_compile}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return model, raw_encoder, compiled_encoder, vanilla_sd


def read_state_dict_cpu(ckpt_path: str, vanilla_sd: dict) -> dict:
    if ckpt_path == "vanilla":
        return vanilla_sd
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        st = ck["model_state_dict"]
    elif isinstance(ck, dict) and "model" in ck:
        st = ck["model"]
    elif isinstance(ck, dict) and "state_dict" in ck:
        st = ck["state_dict"]
    else:
        st = ck
    if any("_orig_mod." in k for k in st):
        st = {k.replace("_orig_mod.", ""): v for k, v in st.items()}
    return st


def install_state_dict_inplace(model, raw_encoder, compiled_encoder, st: dict):
    model.encoder = raw_encoder
    res = model.load_state_dict(st, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    model.encoder = compiled_encoder
    model.eval()


@torch.no_grad()
def encode_masked_patches(model, x, im, pm):
    from momentfm.utils.masking import Masking

    x = x.unsqueeze(1)
    w = im.unsqueeze(1).float()
    n = w.sum(-1, keepdim=True).clamp(min=1.0)
    mean = (x * w).sum(-1, keepdim=True) / n
    std = (((x - mean) ** 2 * w).sum(-1, keepdim=True) / n).sqrt().clamp(min=1e-8)
    xn = (x - mean) / std * w
    seq_mask = pm.float().repeat_interleave(PL, dim=1)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        x_enc = model.normalizer(x=xn, mask=seq_mask * im, mode="norm")
        x_enc = torch.nan_to_num(x_enc, nan=0.0, posinf=0.0, neginf=0.0)
        x_tok = model.tokenizer(x=x_enc)
        enc_in = model.patch_embedding(x_tok, mask=seq_mask)
        B, C, P, D = enc_in.shape
        enc_in = enc_in.reshape(B * C, P, D)
        patch_view_mask = Masking.convert_seq_to_patch_view(im, model.patch_len)
        attention_mask = patch_view_mask.repeat_interleave(C, dim=0)
        enc_out = model.encoder(inputs_embeds=enc_in, attention_mask=attention_mask).last_hidden_state
        enc_out = enc_out.reshape(B, P, D)

    rev_mean = model.normalizer.mean.float().reshape(B, 1)
    rev_std = model.normalizer.stdev.float().reshape(B, 1)

    m_bool = pm == 0
    b_idx, p_idx = m_bool.nonzero(as_tuple=True)
    H_m = enc_out[b_idx, p_idx].float()
    s_m = rev_std[b_idx]
    mu_m = rev_mean[b_idx]

    xn_patches = xn.squeeze(1).reshape(B, P, PL)
    Y_m = xn_patches[b_idx, p_idx].float() - mu_m

    ones = torch.ones((H_m.shape[0], 1), device=H_m.device, dtype=torch.float32)
    Z_m = torch.cat([H_m, ones], dim=1) * s_m
    return Z_m, Y_m


@torch.no_grad()
def fit_closed_form_head(model, pile_fit, pile_iv, bs: int):
    device = pile_fit[0].device
    D1 = D_MODEL + 1

    A_fit = torch.zeros((D1, D1), device=device, dtype=torch.float64)
    B_fit = torch.zeros((D1, PL), device=device, dtype=torch.float64)
    n_fit_patches = 0
    X_f, im_f, pm_f = pile_fit
    for j in range(0, len(X_f), bs):
        Z, Y = encode_masked_patches(model, X_f[j : j + bs], im_f[j : j + bs], pm_f[j : j + bs])
        Z64, Y64 = Z.double(), Y.double()
        A_fit.addmm_(Z64.T, Z64)
        B_fit.addmm_(Z64.T, Y64)
        n_fit_patches += Z.shape[0]

    A_iv = torch.zeros((D1, D1), device=device, dtype=torch.float64)
    B_iv = torch.zeros((D1, PL), device=device, dtype=torch.float64)
    C_iv = 0.0
    n_iv_patches = 0
    X_v, im_v, pm_v = pile_iv
    for j in range(0, len(X_v), bs):
        Z, Y = encode_masked_patches(model, X_v[j : j + bs], im_v[j : j + bs], pm_v[j : j + bs])
        Z64, Y64 = Z.double(), Y.double()
        A_iv.addmm_(Z64.T, Z64)
        B_iv.addmm_(Z64.T, Y64)
        C_iv += float((Y64 * Y64).sum().item())
        n_iv_patches += Z.shape[0]

    eye = torch.eye(D1, device=device, dtype=torch.float64)
    eye[-1, -1] = 0.0

    best_lam, best_iv_mse, best_theta = None, float("inf"), None
    for lam in RIDGE_LAMBDAS:
        theta = torch.linalg.solve(A_fit + lam * eye, B_fit)
        se_iv = float(
            (theta * (A_iv @ theta)).sum().item()
            - 2.0 * (theta * B_iv).sum().item()
            + C_iv
        )
        mse_iv = se_iv / (n_iv_patches * PL)
        if mse_iv < best_iv_mse:
            best_iv_mse = mse_iv
            best_lam = lam
            best_theta = theta

    W = best_theta[:-1, :].T.contiguous().float()
    b = best_theta[-1, :].contiguous().float()
    model.head.linear.weight.copy_(W)
    model.head.linear.bias.copy_(b)
    return dict(
        best_lam=best_lam,
        best_iv_mse=best_iv_mse,
        n_fit_patches=n_fit_patches,
        n_iv_patches=n_iv_patches,
        head_W=W.cpu().numpy(),
        head_b=b.cpu().numpy(),
    )


@torch.no_grad()
def se_batch(model, x, im, pm):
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


def eval_one_checkpoint(model, datasets, bs: int):
    out = {}
    for task, (X, im, pm, ref_cnt) in datasets.items():
        se_list, cnt_list = [], []
        for j in range(0, len(X), bs):
            a, b = se_batch(model, X[j : j + bs], im[j : j + bs], pm[j : j + bs])
            se_list.append(a)
            cnt_list.append(b)
        se = np.concatenate(se_list)
        cnt = np.concatenate(cnt_list)
        assert np.isfinite(se).all(), f"non-finite SE in {task}"
        if ref_cnt is not None:
            assert np.allclose(cnt, ref_cnt), f"count mismatch in {task}"
        out[task] = se
        if task == "pile":
            out["pile_cnt"] = cnt
    return out


def cluster_boot_diff(se_a, se_b, cnt, groups, n=2000, seed=0):
    diff = se_a - se_b
    g = pd.factorize(groups)[0]
    G = g.max() + 1
    num = np.bincount(g, diff, G)
    den = np.bincount(g, cnt, G)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (n, G))
    est = num[idx].sum(1) / den[idx].sum(1)
    return float(diff.sum() / cnt.sum()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def summarize_and_plot(entries):
    src = pile_source_labels(WindowCache(PILE_CACHE).n_val)
    pile_sources = sorted(set(src))
    baselines = json.loads(LARGE_BASE.read_text())
    pile_base, gen_base = baselines["pile"], baselines["general"]
    gen_cnt = {t: np.load(RQ0_DATA / f"{t}_base_se.npz")["count"] for t in GEN_TASKS}
    gen_grp = {t: pd.read_csv(RQ0_DATA / f"{t}_meta.csv")["group"].astype(str).to_numpy() for t in GEN_TASKS}

    van_npz = np.load(PER_CKPT / "vanilla_large.npz")
    van_pile = float(van_npz["pile"].sum() / van_npz["pile_cnt"].sum())
    van_g3 = float(np.exp(np.mean([np.log(float(van_npz[t].sum() / gen_cnt[t].sum())) for t in GEN_TASKS])))

    rows = []
    for e in entries:
        f = PER_CKPT / f"{e['label']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        p_se, p_cnt = z["pile"], z["pile_cnt"]
        row = dict(
            label=e["label"],
            arm=e["arm"],
            lr=e["lr"],
            seed=e["seed"],
            N=e["N"],
            best_lam=float(z["best_lam"]),
            iv_mse=float(z["best_iv_mse"]),
            pile_loss=float(p_se.sum() / p_cnt.sum()),
        )
        for s in pile_sources:
            m = src == s
            row[f"pile_{s}"] = float(p_se[m].sum() / p_cnt[m].sum())
        for t in GEN_TASKS:
            row[t] = float(z[t].sum() / gen_cnt[t].sum())
        row["general3_geomean"] = float(np.exp(np.mean([np.log(row[t]) for t in GEN_TASKS])))
        row["delta_pile_pct"] = 100.0 * (row["pile_loss"] - van_pile) / van_pile
        row["delta_g3_pct"] = 100.0 * (row["general3_geomean"] - van_g3) / van_g3
        for t in GEN_TASKS:
            if e["label"] == "vanilla_large":
                row[f"delta_{t}"], row[f"ci_lo_{t}"], row[f"ci_hi_{t}"] = 0.0, 0.0, 0.0
            else:
                d, lo, hi = cluster_boot_diff(z[t], van_npz[t], gen_cnt[t], gen_grp[t])
                row[f"delta_{t}"], row[f"ci_lo_{t}"], row[f"ci_hi_{t}"] = d, lo, hi
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary_large_head_refit.csv", index=False)

    cols = [
        "label", "N", "best_lam", "pile_loss", "pile_anomaly", "pile_autoformer",
        "pile_classification", "pile_monash", "ETTh1", "weather", "exchange_rate",
        "general3_geomean", "delta_pile_pct", "delta_g3_pct",
    ]
    print("\n=== MOMENT-1-Large Frozen-Encoder Head-Refit (Pile Train -> Eval) Summary (MSE ↓) ===", flush=True)
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    plot_large_head_refit(df, pile_base, gen_base)
    if SMALL_HR_SUM.exists():
        plot_small_vs_large(pd.read_csv(SMALL_HR_SUM), df, pile_base, gen_base)


def plot_large_head_refit(df: pd.DataFrame, pile_base: dict, gen_base: dict):
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    C_CPT5 = "#E69F00"  # CPT lr=1e-5 (sensitivity, warm amber)
    C_CPT3 = "#D55E00"  # CPT lr=3e-4 (main warm start, deep orange)
    C_SCR  = "#0072B2"  # Scratch lr=3e-4 (cold start, deep blue)
    C_VAN  = "#334155"

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "axes.labelcolor": INK, "text.color": INK,
    })

    all_x = [0] + BUDGETS
    x_labels = ["0\n(van)", "2k", "4k", "8k", "16k", "32k", "64k", "128k"]
    xpos = {n: i for i, n in enumerate(all_x)}
    van_row = df[df["label"] == "vanilla_large"].iloc[0]

    panels = [
        ("pile_loss", "Time Series Pile (All, 34k win)", pile_base["linear"]["pile_loss"]),
        ("general3_geomean", "General 3 Geomean (ETTh1/Weather/Exch)", None),
        ("ETTh1", "ETTh1 (General)", gen_base["ETTh1"]["linear"]),
        ("weather", "Weather (General)", gen_base["weather"]["linear"]),
        ("exchange_rate", "Exchange Rate (General)", gen_base["exchange_rate"]["linear"]),
        ("pile_anomaly", "Pile: Anomaly", pile_base["linear"]["pile_anomaly"]),
        ("pile_autoformer", "Pile: Autoformer", pile_base["linear"]["pile_autoformer"]),
        ("pile_classification", "Pile: Classification", pile_base["linear"]["pile_classification"]),
        ("pile_monash", "Pile: Monash", pile_base["linear"]["pile_monash"]),
    ]
    arm_specs = [
        ("cpt_lr1e-5", "Large CPT lr=1e-5 (s0)", C_CPT5, "o", True),
        ("cpt_lr3e-4", "Large CPT lr=3e-4 (s0)", C_CPT3, "D", True),
        ("scratch_lr3e-4", "Large Scratch lr=3e-4 (s0)", C_SCR, "s", False),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.8), facecolor="white")
    axes = axes.ravel()
    for idx, (col, title, lin_ref) in enumerate(panels):
        ax = axes[idx]
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        van_y = float(van_row[col])
        ax.axhline(van_y, color=C_VAN, ls="--", lw=1.2, label="Vanilla Large N=0 (head-refit)" if idx == 0 else None, zorder=1)
        if lin_ref is not None:
            ax.axhline(lin_ref, color="#94a3b8", ls=":", lw=1.0, label="Linear interp" if idx == 0 else None, zorder=1)
        for arm_key, arm_label, color, mk, connect_van in arm_specs:
            sub = df[df["arm"] == arm_key].sort_values("N")
            if sub.empty:
                continue
            xs = [xpos[int(n)] for n in sub["N"]]
            ys = [float(v) for v in sub[col]]
            if connect_van:
                ax.plot([0, xs[0]], [van_y, ys[0]], color=color, ls="--", lw=1.0, alpha=0.55, zorder=2)
            ax.plot(
                xs, ys, color=color, marker=mk, ms=5.8, lw=1.9,
                markeredgecolor="white", markeredgewidth=0.9,
                label=arm_label if idx == 0 else None, zorder=3,
            )
        ax.scatter([0], [van_y], color=C_VAN, marker="*", s=120, zorder=5)
        ax.set_xticks(range(len(all_x)), x_labels)
        ax.set_title(title)
        if idx % 3 == 0:
            ax.set_ylabel("Masked MSE ↓")
        if idx >= 6:
            ax.set_xlabel("Pretraining budget (steps)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle(
        "MOMENT-1-Large Representation-Level Forgetting — Frozen-Encoder Closed-Form Head-Refit on Pile Train (MSE ↓)",
        fontsize=12.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"forgetting_curves_large_head_refit.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {OUT / 'forgetting_curves_large_head_refit.png'} and .pdf", flush=True)


def plot_small_vs_large(df_s: pd.DataFrame, df_l: pd.DataFrame, pile_base: dict, gen_base: dict):
    """Direct apples-to-apples Small vs Large head-refit comparison on 6 key metrics."""
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    all_x = [0] + BUDGETS
    x_labels = ["0\n(van)", "2k", "4k", "8k", "16k", "32k", "64k", "128k"]
    xpos = {n: i for i, n in enumerate(all_x)}

    van_s = df_s[df_s["label"] == "vanilla_small"].iloc[0]
    van_l = df_l[df_l["label"] == "vanilla_large"].iloc[0]

    panels = [
        ("pile_loss", "Time Series Pile (All, 34k win)"),
        ("pile_anomaly", "Pile: Anomaly (Key Forgetting Probe)"),
        ("general3_geomean", "General 3 Geomean (ETTh1/Weather/Exch)"),
        ("ETTh1", "ETTh1 (General)"),
        ("pile_autoformer", "Pile: Autoformer"),
        ("pile_monash", "Pile: Monash"),
    ]

    # Solid = Large, Dashed = Small; Warm Orange/Amber = CPT, Cold Blue = Scratch
    curves = [
        (df_l, van_l, "cpt_lr1e-5",     "Large CPT lr=1e-5",     "#D97706", "o", "-",  2.0, True),
        (df_l, van_l, "cpt_lr3e-4",     "Large CPT lr=3e-4",     "#D55E00", "D", "-",  2.2, True),
        (df_l, van_l, "scratch_lr3e-4", "Large Scratch lr=3e-4", "#0072B2", "s", "-",  2.0, False),
        (df_s, van_s, "cpt_lr1e-4",     "Small CPT lr=1e-4",     "#FBBF24", "o", "--", 1.7, True),
        (df_s, van_s, "cpt_lr1e-3",     "Small CPT lr=1e-3",     "#FB923C", "D", "--", 1.8, True),
        (df_s, van_s, "scratch_lr1e-3", "Small Scratch lr=1e-3", "#56B4E9", "s", "--", 1.6, False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.8), facecolor="white")
    axes = axes.ravel()
    for idx, (col, title) in enumerate(panels):
        ax = axes[idx]
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

        vy_l, vy_s = float(van_l[col]), float(van_s[col])
        ax.axhline(vy_l, color="#0f172a", ls=":", lw=1.0, alpha=0.6)
        ax.axhline(vy_s, color="#64748b", ls=":", lw=1.0, alpha=0.6)

        for df_cur, vrow, arm_k, lab, color, mk, ls, lw, conn in curves:
            sub = df_cur[df_cur["arm"] == arm_k].sort_values("N")
            if sub.empty:
                continue
            xs = [xpos[int(n)] for n in sub["N"]]
            ys = [float(v) for v in sub[col]]
            if conn:
                xs = [0] + xs
                ys = [float(vrow[col])] + ys
            ax.plot(
                xs, ys, color=color, marker=mk, ls=ls, lw=lw, ms=5.2,
                markeredgecolor="white", markeredgewidth=0.7,
                label=lab if idx == 0 else None, zorder=4 if ls == "-" else 3,
            )

        ax.scatter([0], [vy_l], color="#0f172a", marker="*", s=130, zorder=6, label="Vanilla Large (N=0)" if idx == 0 else None)
        ax.scatter([0], [vy_s], color="#64748b", marker="P", s=85, zorder=6, label="Vanilla Small (N=0)" if idx == 0 else None)
        ax.set_xticks(range(len(all_x)), x_labels)
        ax.set_title(title)
        if idx % 3 == 0:
            ax.set_ylabel("Masked MSE ↓")
        if idx >= 3:
            ax.set_xlabel("Pretraining budget (steps)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=False, fontsize=9.2)
    fig.suptitle(
        "Small vs Large Representation-Level Forgetting — Frozen-Encoder Head-Refit (Solid=Large, Dashed=Small, MSE ↓)",
        fontsize=12.8, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"small_vs_large_head_refit_comparison.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {OUT / 'small_vs_large_head_refit_comparison.png'} and .pdf", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--n-train", type=int, default=160000)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    PER_CKPT.mkdir(parents=True, exist_ok=True)
    entries = discover_checkpoints()
    print(f"[plan] Discovered {len(entries)} Large checkpoints: {[e['label'] for e in entries]}", flush=True)

    if not args.summary_only:
        todo = [e for e in entries if not (PER_CKPT / f"{e['label']}.npz").exists()]
        if todo:
            device = torch.device("cuda")
            pile_fit, pile_iv, eval_ds = load_all_data_to_gpu(device, n_train_sub=args.n_train)
            model, raw_enc, comp_enc, vanilla_sd = build_fast_large_skeleton(
                device, use_compile=not args.no_compile
            )
            t_all = time.time()
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(read_state_dict_cpu, todo[0]["path"], vanilla_sd)
                for i, e in enumerate(todo, 1):
                    t0 = time.time()
                    st = fut.result()
                    if i < len(todo):
                        fut = pool.submit(read_state_dict_cpu, todo[i]["path"], vanilla_sd)
                    install_state_dict_inplace(model, raw_enc, comp_enc, st)
                    del st
                    t_load = time.time() - t0

                    t_fit0 = time.time()
                    fit_info = fit_closed_form_head(model, pile_fit, pile_iv, bs=args.batch_size)
                    t_fit = time.time() - t_fit0

                    res = eval_one_checkpoint(model, eval_ds, bs=args.batch_size)
                    t_tot = time.time() - t0

                    f_out = PER_CKPT / f"{e['label']}.npz"
                    tmp = f_out.with_suffix(".tmp.npz")
                    np.savez(
                        tmp,
                        **res,
                        best_lam=fit_info["best_lam"],
                        best_iv_mse=fit_info["best_iv_mse"],
                        head_W=fit_info["head_W"],
                        head_b=fit_info["head_b"],
                        path=e["path"],
                    )
                    os.replace(tmp, f_out)

                    p_mse = float(res["pile"].sum() / res["pile_cnt"].sum())
                    g_str = "  ".join(
                        f"{t}:{float(res[t].sum() / np.load(RQ0_DATA / f'{t}_base_se.npz')['count'].sum()):.4f}"
                        for t in GEN_TASKS
                    )
                    print(
                        f"[{i:2d}/{len(todo)}] {e['label']:30s}  lam={fit_info['best_lam']:g}  "
                        f"iv:{fit_info['best_iv_mse']:.4f}  pile:{p_mse:.4f}  {g_str}  "
                        f"({t_tot:.1f}s, load={t_load:.1f}s, fit={t_fit:.1f}s)",
                        flush=True,
                    )
            print(f"[done] Evaluated {len(todo)} Large checkpoints in {time.time() - t_all:.1f}s", flush=True)
        else:
            print("[plan] All discovered Large checkpoints already evaluated.", flush=True)

    summarize_and_plot(entries)


if __name__ == "__main__":
    main()
