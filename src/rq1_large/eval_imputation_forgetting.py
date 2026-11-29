#!/usr/bin/env python3
"""Fast zero-shot imputation forgetting evaluation for MOMENT-1-Large (CPT + Scratch s0).

Evaluates masked-reconstruction MSE on:
  1. Time Series Pile (official MOMENT scope, val = 33,997 windows, 4 sources:
     anomaly / autoformer / classification / monash) — 100% identical masks & normalization
     to manufacturing_adaptation_strategy/scripts/07_eval_pile.py (ValStream batch=2048).
  2. General-domain 3 tasks (ETTh1, weather, exchange_rate; 80,871 windows total) —
     100% identical windows, masks & normalization to rq0_domain_gap_eval/scripts/40_imputation.py.

Speedups (mathematically equivalent under bf16 autocast):
  - FastT5 patch (SDPA scale=1.0, fused F.gelu, fused F.rms_norm)
  - Single MOMENT-1-Large skeleton + torch.compile(encoder, dynamic=True), weights updated in-place
  - All 114,868 windows (~235 MB) pre-loaded onto GPU once; inference at batch_size=4096
  - Automatic numerical equivalence verification against existing rq0_domain_gap_eval/results/imputation/vanilla_large.npz

Resumable: existing per_ckpt/<label>.npz files are skipped automatically, so adding new
checkpoints (e.g., large_cpt_lr3e-4_s0 2k/4k/8k/16k/64k later) only runs the new ones.

Usage:
  python eval_imputation_forgetting.py                # run missing checkpoints + summarize + plot
  python eval_imputation_forgetting.py --summary-only # summarize + plot from saved npz
  python eval_imputation_forgetting.py --include-v3 --include-extra-seeds
"""
import argparse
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
RUNS = HERE / "runs"
OUT = HERE / "results" / "imputation_forgetting"
PER_CKPT = OUT / "per_ckpt"

PILE_CACHE = PRJ / "manufacturing_adaptation_strategy/cache/pile_official_seq512"
RQ0_DATA = PRJ / "rq0_domain_gap_eval/data/imputation"
RQ0_REF_VANILLA = PRJ / "rq0_domain_gap_eval/results/imputation/vanilla_large.npz"
V3_LARGE_CKPT = PRJ / "final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_large/checkpoint_moment_joint_final.pth"

HF_REV_LARGE = "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc"
GEN_TASKS = ["ETTh1", "weather", "exchange_rate"]
PL = 8
BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000]

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PRJ / "cpt_vs_scratch/train"))
from data import ValStream, WindowCache  # noqa: E402
from fast_t5 import patch_t5_fast  # noqa: E402


def discover_checkpoints(include_v3: bool = False, include_extra_seeds: bool = False):
    """Return list of dicts describing checkpoints to evaluate (only existing paths)."""
    entries = [
        dict(
            label="vanilla_large",
            arm="vanilla",
            lr="0",
            seed=0,
            N=0,
            path="vanilla",
        )
    ]

    # Large CPT lr=1e-5 s0 (2k..64k)
    for n in BUDGETS:
        p_main = RUNS / "large_cpt_lr1e-5_s0" / "models" / f"model_N{n:06d}.pth"
        p_early = RUNS / "large_cpt_lr1e-5_s0_early" / "models" / f"model_N{n:06d}.pth"
        p = p_main if p_main.exists() else (p_early if p_early.exists() else None)
        if p is not None:
            entries.append(
                dict(
                    label=f"large_cpt_lr1e-5_s0_N{n}",
                    arm="cpt_lr1e-5",
                    lr="1e-5",
                    seed=0,
                    N=n,
                    path=str(p),
                )
            )

    # Large CPT lr=3e-4 s0 (auto-discovers whatever budgets exist)
    for n in BUDGETS:
        p_main = RUNS / "large_cpt_lr3e-4_s0" / "models" / f"model_N{n:06d}.pth"
        p_early = RUNS / "large_cpt_lr3e-4_s0_early" / "models" / f"model_N{n:06d}.pth"
        p = p_main if p_main.exists() else (p_early if p_early.exists() else None)
        if p is not None:
            entries.append(
                dict(
                    label=f"large_cpt_lr3e-4_s0_N{n}",
                    arm="cpt_lr3e-4",
                    lr="3e-4",
                    seed=0,
                    N=n,
                    path=str(p),
                )
            )

    # Large Scratch lr=3e-4 s0 (2k..64k)
    seeds = [0, 1, 2] if include_extra_seeds else [0]
    for s in seeds:
        for n in BUDGETS:
            p = RUNS / f"large_scratch_lr3e-4_s{s}" / "models" / f"model_N{n:06d}.pth"
            if p.exists():
                entries.append(
                    dict(
                        label=f"large_scratch_lr3e-4_s{s}_N{n}",
                        arm=f"scratch_lr3e-4_s{s}" if s > 0 else "scratch_lr3e-4",
                        lr="3e-4",
                        seed=s,
                        N=n,
                        path=str(p),
                    )
                )

    if include_v3 and V3_LARGE_CKPT.exists():
        entries.append(
            dict(
                label="v3_large",
                arm="v3_large",
                lr="1e-5",
                seed=0,
                N=-1,
                path=str(V3_LARGE_CKPT),
            )
        )

    return entries


def pile_source_labels(n_val: int) -> np.ndarray:
    dc = json.loads((PILE_CACHE / "domain_counts.json").read_text())
    lab = np.concatenate(
        [np.full(v["val_windows"], k.split("/")[0], dtype=object) for k, v in dc.items()]
    )
    assert len(lab) == n_val, (len(lab), n_val)
    return lab


def load_eval_datasets_to_gpu(device: torch.device):
    """Load Pile (ValStream batch=2048 masks) + General 3 tasks onto GPU once."""
    t0 = time.time()
    datasets = {}

    # 1. Time Series Pile (exact ValStream(cache, 2048) masks matching 07_eval_pile.py)
    cache = WindowCache(PILE_CACHE)
    vs = ValStream(cache, 2048)
    xs, ims, pms = [], [], []
    for b in range(len(vs)):
        batch = vs[b]
        xs.append(batch["x"])
        ims.append(batch["input_mask"].long())
        pms.append(batch["patch_mask"])
    X_pile = torch.cat(xs, dim=0)
    im_pile = torch.cat(ims, dim=0)
    pm_pile = torch.cat(pms, dim=0)
    assert len(X_pile) == cache.n_val
    datasets["pile"] = (
        X_pile.to(device, non_blocking=True),
        im_pile.to(device, non_blocking=True),
        pm_pile.to(device, non_blocking=True),
        None,
    )

    # 2. General 3 tasks (exact rq0_domain_gap_eval/data/imputation windows & masks)
    for task in GEN_TASKS:
        X = torch.from_numpy(np.load(RQ0_DATA / f"{task}_X.npy"))
        obs = np.load(RQ0_DATA / f"{task}_obs.npy")
        pm = torch.from_numpy(np.load(RQ0_DATA / f"{task}_mask.npy"))
        L = X.shape[1]
        im = torch.from_numpy((np.arange(L)[None] >= (L - obs)[:, None]).astype(np.int64))
        base = np.load(RQ0_DATA / f"{task}_base_se.npz")
        datasets[task] = (
            X.to(device, non_blocking=True),
            im.to(device, non_blocking=True),
            pm.to(device, non_blocking=True),
            base["count"].copy(),
        )

    total_win = sum(v[0].shape[0] for v in datasets.values())
    torch.cuda.synchronize()
    print(
        f"[data] Preloaded {total_win:,} windows (pile={len(X_pile):,}, "
        + ", ".join(f"{t}={datasets[t][0].shape[0]:,}" for t in GEN_TASKS)
        + f") to GPU in {time.time() - t0:.1f}s",
        flush=True,
    )
    return datasets


def build_fast_large_skeleton(device: torch.device, use_compile: bool = True):
    """Build MOMENT-1-Large reconstruction model once with FastT5 (+ optional torch.compile)."""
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


def load_weights_inplace(model, raw_encoder, compiled_encoder, vanilla_sd, ckpt_path: str):
    """Update model weights in-place without triggering torch.compile recompilation."""
    if ckpt_path == "vanilla":
        st = vanilla_sd
    else:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "model_state_dict" in ck:
            st = ck["model_state_dict"]
        elif isinstance(ck, dict) and "state_dict" in ck:
            st = ck["state_dict"]
        else:
            st = ck
        if any("_orig_mod." in k for k in st):
            st = {k.replace("_orig_mod.", ""): v for k, v in st.items()}

    model.encoder = raw_encoder
    res = model.load_state_dict(st, strict=True)
    assert not res.missing_keys and not res.unexpected_keys, (res.missing_keys, res.unexpected_keys)
    model.encoder = compiled_encoder
    model.eval()


@torch.no_grad()
def se_batch(model, x, im, pm):
    """100% identical math to 40_imputation.py and 07_eval_pile.py."""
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


def verify_vanilla_equivalence(van_res):
    """Compare FastT5+compile vanilla_large general-3 MSE against eager 40_imputation.py result."""
    if not RQ0_REF_VANILLA.exists():
        print("[verify] Reference vanilla_large.npz not found; skipping equivalence check.", flush=True)
        return
    ref = np.load(RQ0_REF_VANILLA)
    print("[verify] Numerical equivalence vs eager 40_imputation.py (vanilla_large):", flush=True)
    for task in GEN_TASKS:
        cnt = np.load(RQ0_DATA / f"{task}_base_se.npz")["count"]
        m_fast = float(van_res[task].sum() / cnt.sum())
        m_eager = float(ref[task].sum() / cnt.sum())
        diff = abs(m_fast - m_eager)
        print(f"  {task:15s}: fast={m_fast:.6f}  eager={m_eager:.6f}  abs_diff={diff:.2e}", flush=True)
        assert diff < 2e-3, f"Equivalence check failed on {task}: diff={diff}"


def compute_pile_baselines():
    """Compute Mean (0) and Linear interpolation masked MSE on Pile val (cached)."""
    f_base = OUT / "pile_baselines.json"
    if f_base.exists():
        return json.loads(f_base.read_text())
    cache = WindowCache(PILE_CACHE)
    vs = ValStream(cache, 2048)
    src = pile_source_labels(cache.n_val)
    mean_se = np.empty(cache.n_val, dtype=np.float64)
    lin_se = np.empty(cache.n_val, dtype=np.float64)
    cnt = np.empty(cache.n_val, dtype=np.float64)
    t = np.arange(512)
    off = 0
    for b in range(len(vs)):
        batch = vs[b]
        X = batch["x"].numpy().astype(np.float64)
        im = batch["input_mask"].numpy() > 0
        pm = batch["patch_mask"].numpy()
        seq = np.repeat(pm, PL, axis=1).astype(bool)
        for i in range(len(X)):
            w = im[i]
            obs_x = X[i, w]
            mu = obs_x.mean()
            sd = max(float(np.sqrt(((obs_x - mu) ** 2).mean())), 1e-8)
            xn = (X[i] - mu) / sd
            tgt = (~seq[i]) & w
            o = seq[i] & w
            pred = np.interp(t[tgt], t[o], xn[o])
            mean_se[off] = float((xn[tgt] ** 2).sum())
            lin_se[off] = float(((pred - xn[tgt]) ** 2).sum())
            cnt[off] = float(tgt.sum())
            off += 1
    res = {
        "mean": {"pile_loss": float(mean_se.sum() / cnt.sum())},
        "linear": {"pile_loss": float(lin_se.sum() / cnt.sum())},
    }
    for s in sorted(set(src)):
        m = src == s
        res["mean"][f"pile_{s}"] = float(mean_se[m].sum() / cnt[m].sum())
        res["linear"][f"pile_{s}"] = float(lin_se[m].sum() / cnt[m].sum())
    f_base.write_text(json.dumps(res, indent=2))
    return res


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
    pile_base = compute_pile_baselines()

    gen_cnt = {t: np.load(RQ0_DATA / f"{t}_base_se.npz")["count"] for t in GEN_TASKS}
    gen_base = {
        t: {
            "mean": float(np.load(RQ0_DATA / f"{t}_base_se.npz")["mean"].sum() / gen_cnt[t].sum()),
            "linear": float(np.load(RQ0_DATA / f"{t}_base_se.npz")["linear"].sum() / gen_cnt[t].sum()),
        }
        for t in GEN_TASKS
    }
    gen_grp = {t: pd.read_csv(RQ0_DATA / f"{t}_meta.csv")["group"].astype(str).to_numpy() for t in GEN_TASKS}

    van_npz = np.load(PER_CKPT / "vanilla_large.npz")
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
            pile_loss=float(p_se.sum() / p_cnt.sum()),
        )
        for s in pile_sources:
            m = src == s
            row[f"pile_{s}"] = float(p_se[m].sum() / p_cnt[m].sum())
        for t in GEN_TASKS:
            row[t] = float(z[t].sum() / gen_cnt[t].sum())
        row["general3_geomean"] = float(np.exp(np.mean([np.log(row[t]) for t in GEN_TASKS])))
        # Deltas vs vanilla_large
        row["delta_pile"] = row["pile_loss"] - float(van_npz["pile"].sum() / van_npz["pile_cnt"].sum())
        row["delta_pile_pct"] = 100.0 * row["delta_pile"] / float(van_npz["pile"].sum() / van_npz["pile_cnt"].sum())
        van_g3 = float(np.exp(np.mean([np.log(float(van_npz[t].sum() / gen_cnt[t].sum())) for t in GEN_TASKS])))
        row["delta_g3_pct"] = 100.0 * (row["general3_geomean"] - van_g3) / van_g3
        for t in GEN_TASKS:
            if e["label"] == "vanilla_large":
                row[f"delta_{t}"], row[f"ci_lo_{t}"], row[f"ci_hi_{t}"] = 0.0, 0.0, 0.0
            else:
                d, lo, hi = cluster_boot_diff(z[t], van_npz[t], gen_cnt[t], gen_grp[t])
                row[f"delta_{t}"], row[f"ci_lo_{t}"], row[f"ci_hi_{t}"] = d, lo, hi
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)

    # Save baselines alongside for reference
    baselines_all = {"pile": pile_base, "general": gen_base}
    (OUT / "baselines.json").write_text(json.dumps(baselines_all, indent=2))

    # Print clean summary table
    cols = [
        "label", "N", "pile_loss", "pile_anomaly", "pile_autoformer",
        "pile_classification", "pile_monash", "ETTh1", "weather", "exchange_rate",
        "general3_geomean", "delta_pile_pct", "delta_g3_pct",
    ]
    print("\n=== MOMENT-1-Large Zero-Shot Imputation Forgetting Summary (MSE ↓) ===", flush=True)
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    print("\nSimple baselines:", flush=True)
    print(
        f"  Pile      : mean={pile_base['mean']['pile_loss']:.4f}, linear={pile_base['linear']['pile_loss']:.4f} "
        f"(anom={pile_base['linear']['pile_anomaly']:.4f}, autof={pile_base['linear']['pile_autoformer']:.4f}, "
        f"cls={pile_base['linear']['pile_classification']:.4f}, monash={pile_base['linear']['pile_monash']:.4f})",
        flush=True,
    )
    for t in GEN_TASKS:
        print(f"  {t:10s}: mean={gen_base[t]['mean']:.4f}, linear={gen_base[t]['linear']:.4f}", flush=True)

    # ---------- Plot ----------
    plot_forgetting(df, pile_base, gen_base)


def plot_forgetting(df: pd.DataFrame, pile_base: dict, gen_base: dict):
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    C_CPT5 = "#E69F00"  # CPT lr=1e-5 (sensitivity, warm amber)
    C_CPT3 = "#D55E00"  # CPT lr=3e-4 (main warm start, deep orange)
    C_SCR  = "#0072B2"  # Scratch lr=3e-4 (cold start, deep blue)
    C_VAN  = "#334155"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
    })

    all_x = [0] + BUDGETS
    x_labels = ["0\n(van)", "2k", "4k", "8k", "16k", "32k", "64k"]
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

    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), facecolor="white")
    axes = axes.ravel()

    arm_specs = [
        ("cpt_lr1e-5", "Large CPT lr=1e-5 (s0)", C_CPT5, "o", True),
        ("cpt_lr3e-4", "Large CPT lr=3e-4 (s0)", C_CPT3, "D", True),
        ("scratch_lr3e-4", "Large Scratch lr=3e-4 (s0)", C_SCR, "s", False),
    ]

    for idx, (col, title, lin_ref) in enumerate(panels):
        ax = axes[idx]
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        van_y = float(van_row[col])
        ax.axhline(van_y, color=C_VAN, ls="--", lw=1.1, label="Vanilla Large (N=0)" if idx == 0 else None, zorder=1)
        if lin_ref is not None:
            ax.axhline(lin_ref, color="#94a3b8", ls=":", lw=1.0, label="Linear interp" if idx == 0 else None, zorder=1)

        for arm_key, arm_label, color, mk, connect_van in arm_specs:
            sub = df[df["arm"] == arm_key].sort_values("N")
            if sub.empty:
                continue
            xs = [xpos[int(n)] for n in sub["N"]]
            ys = [float(v) for v in sub[col]]
            if connect_van:
                # faint dashed connector from N=0 vanilla to first trained budget
                ax.plot([0, xs[0]], [van_y, ys[0]], color=color, ls="--", lw=1.0, alpha=0.55, zorder=2)
            ax.plot(
                xs, ys, color=color, marker=mk, ms=6.5 if arm_key == "cpt_lr3e-4" else 5.5,
                lw=1.9, markeredgecolor="white", markeredgewidth=0.9,
                label=arm_label if idx == 0 else None, zorder=4 if arm_key == "cpt_lr3e-4" else 3,
            )

        # plot vanilla marker at x=0
        ax.scatter([0], [van_y], color=C_VAN, marker="*", s=110, zorder=5)
        ax.set_xticks(range(len(all_x)), x_labels)
        ax.set_title(title)
        if idx % 3 == 0:
            ax.set_ylabel("Masked MSE ↓")
        if idx >= 6:
            ax.set_xlabel("Pretraining budget (steps)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle(
        "MOMENT-1-Large Catastrophic Forgetting Check — Zero-Shot Imputation (Pile + General 3, MSE ↓)",
        fontsize=13, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for ext in ("png", "pdf"):
        p = OUT / f"forgetting_curves.{ext}"
        fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {OUT / 'forgetting_curves.png'} and .pdf", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--include-v3", action="store_true")
    ap.add_argument("--include-extra-seeds", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    PER_CKPT.mkdir(parents=True, exist_ok=True)

    entries = discover_checkpoints(
        include_v3=args.include_v3,
        include_extra_seeds=args.include_extra_seeds,
    )
    print(f"[plan] Discovered {len(entries)} checkpoints: {[e['label'] for e in entries]}", flush=True)

    if not args.summary_only:
        todo = [e for e in entries if not (PER_CKPT / f"{e['label']}.npz").exists()]
        if todo:
            device = torch.device("cuda")
            datasets = load_eval_datasets_to_gpu(device)
            model, raw_enc, comp_enc, vanilla_sd = build_fast_large_skeleton(
                device, use_compile=not args.no_compile
            )
            t_all = time.time()
            for i, e in enumerate(todo, 1):
                t0 = time.time()
                load_weights_inplace(model, raw_enc, comp_enc, vanilla_sd, e["path"])
                t_load = time.time() - t0
                res = eval_one_checkpoint(model, datasets, bs=args.batch_size)
                t_tot = time.time() - t0
                f_out = PER_CKPT / f"{e['label']}.npz"
                tmp = f_out.with_suffix(".tmp.npz")
                np.savez(tmp, **res, path=e["path"])
                os.replace(tmp, f_out)
                p_mse = float(res["pile"].sum() / res["pile_cnt"].sum())
                g_str = "  ".join(
                    f"{t}:{float(res[t].sum() / np.load(RQ0_DATA / f'{t}_base_se.npz')['count'].sum()):.4f}"
                    for t in GEN_TASKS
                )
                print(
                    f"[{i:2d}/{len(todo)}] {e['label']:30s}  pile:{p_mse:.4f}  {g_str}  "
                    f"({t_tot:.1f}s, load={t_load:.1f}s)",
                    flush=True,
                )
                if e["label"] == "vanilla_large":
                    verify_vanilla_equivalence(res)
            print(f"[done] Evaluated {len(todo)} checkpoints in {time.time() - t_all:.1f}s", flush=True)
        else:
            print("[plan] All discovered checkpoints already evaluated.", flush=True)

    summarize_and_plot(entries)


if __name__ == "__main__":
    main()
