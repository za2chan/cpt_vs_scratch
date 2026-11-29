#!/usr/bin/env python3
"""Fast zero-shot imputation forgetting evaluation for MOMENT-1-Small (65-domain CPT + Scratch s0).

Evaluates masked-reconstruction MSE on the exact same windows & masks as large_cpt_64k/eval_imputation_forgetting.py:
  1. Time Series Pile (official MOMENT scope, val = 33,997 windows, 4 sources)
  2. General-domain 3 tasks (ETTh1, weather, exchange_rate; 80,871 windows total)

Checkpoints (34 total, seed 0):
  - vanilla_small (N=0)
  - A1_s0_lr1e-4 (CPT lr=1e-4): probe 25..1k + main 2k..128k
  - A1_s0_lr1e-3 (CPT lr=1e-3): probe 25..1k + main 2k..128k
  - A2_s0_lr1e-3 (Scratch lr=1e-3): main 2k..128k

Automatically verifies numerical equivalence against existing rq0_domain_gap_eval/results/imputation/
{vanilla_small,a1_small_64k}.npz.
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
CPT = PRJ / "cpt_vs_scratch"
TRAIN_RUNS = CPT / "train" / "runs"
OUT = HERE / "results_small"
PER_CKPT = OUT / "per_ckpt"

PILE_CACHE = PRJ / "manufacturing_adaptation_strategy/cache/pile_official_seq512"
RQ0_DATA = PRJ / "rq0_domain_gap_eval/data/imputation"
RQ0_RES_IMP = PRJ / "rq0_domain_gap_eval/results/imputation"
LARGE_BASE = CPT / "large_cpt_64k/results/imputation_forgetting/baselines.json"
LARGE_SUM = CPT / "large_cpt_64k/results/imputation_forgetting/summary.csv"

HF_REV_SMALL = "411e288267f82cce86296dbe4d6c8bc533cc162f"
GEN_TASKS = ["ETTh1", "weather", "exchange_rate"]
PL = 8
PROBE_STEPS = [25, 50, 100, 200, 500, 1000]
BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]

sys.path.insert(0, str(CPT / "large_cpt_64k"))
sys.path.insert(0, str(CPT / "train"))
from data import ValStream, WindowCache  # noqa: E402
from fast_t5 import patch_t5_fast  # noqa: E402


def discover_checkpoints(include_probe: bool = True):
    entries = [
        dict(label="vanilla_small", arm="vanilla", stage="init", lr="0", seed=0, N=0, path="vanilla")
    ]
    if include_probe:
        for lr in ("1e-4", "1e-3"):
            for st in PROBE_STEPS:
                p = TRAIN_RUNS / "probe" / f"A1_s0_lr{lr}" / "states" / f"step_{st:06d}.pt"
                if p.exists():
                    entries.append(
                        dict(
                            label=f"A1_s0_lr{lr}_probe_N{st}",
                            arm=f"cpt_lr{lr}",
                            stage="probe",
                            lr=lr,
                            seed=0,
                            N=st,
                            path=str(p),
                        )
                    )
    for arm_code, arm_name, lr in [
        ("A1", "cpt_lr1e-4", "1e-4"),
        ("A1", "cpt_lr1e-3", "1e-3"),
        ("A2", "scratch_lr1e-3", "1e-3"),
    ]:
        for n in BUDGETS:
            p = TRAIN_RUNS / "main" / f"{arm_code}_s0_lr{lr}" / "models" / f"model_N{n:06d}.pth"
            if p.exists():
                entries.append(
                    dict(
                        label=f"{arm_code}_s0_lr{lr}_N{n}",
                        arm=arm_name,
                        stage="main",
                        lr=lr,
                        seed=0,
                        N=n,
                        path=str(p),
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
    t0 = time.time()
    datasets = {}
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
    torch.cuda.synchronize()
    total_win = sum(v[0].shape[0] for v in datasets.values())
    print(f"[data] Preloaded {total_win:,} windows to GPU in {time.time() - t0:.1f}s", flush=True)
    return datasets


def build_fast_small_skeleton(device: torch.device, use_compile: bool = True):
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline

    t0 = time.time()
    snap = snapshot_download("AutonLab/MOMENT-1-small", revision=HF_REV_SMALL, local_files_only=True)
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
        f"[model] Built MOMENT-1-Small skeleton (FastT5={counts}, compile={use_compile}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return model, raw_encoder, compiled_encoder, vanilla_sd


def load_weights_inplace(model, raw_encoder, compiled_encoder, vanilla_sd, ckpt_path: str):
    if ckpt_path == "vanilla":
        st = vanilla_sd
    else:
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
    model.encoder = raw_encoder
    res = model.load_state_dict(st, strict=True)
    assert not res.missing_keys and not res.unexpected_keys, (res.missing_keys, res.unexpected_keys)
    model.encoder = compiled_encoder
    model.eval()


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


def verify_equivalence(label: str, res: dict, ref_name: str):
    f_ref = RQ0_RES_IMP / f"{ref_name}.npz"
    if not f_ref.exists():
        return
    ref = np.load(f_ref)
    print(f"[verify] Numerical equivalence vs eager 41_imputation_small.py ({label} vs {ref_name}):", flush=True)
    for task in GEN_TASKS:
        cnt = np.load(RQ0_DATA / f"{task}_base_se.npz")["count"]
        m_fast = float(res[task].sum() / cnt.sum())
        m_eager = float(ref[task].sum() / cnt.sum())
        diff = abs(m_fast - m_eager)
        print(f"  {task:15s}: fast={m_fast:.6f}  eager={m_eager:.6f}  abs_diff={diff:.2e}", flush=True)
        assert diff < 2e-3, f"Equivalence failed on {label}/{task}: diff={diff}"


def summarize_and_plot(entries):
    src = pile_source_labels(WindowCache(PILE_CACHE).n_val)
    pile_sources = sorted(set(src))
    baselines = json.loads(LARGE_BASE.read_text())
    pile_base, gen_base = baselines["pile"], baselines["general"]
    gen_cnt = {t: np.load(RQ0_DATA / f"{t}_base_se.npz")["count"] for t in GEN_TASKS}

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
            stage=e["stage"],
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
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary_small.csv", index=False)

    cols = [
        "label", "N", "pile_loss", "pile_anomaly", "pile_autoformer",
        "pile_classification", "pile_monash", "ETTh1", "weather", "exchange_rate",
        "general3_geomean",
    ]
    print("\n=== MOMENT-1-Small Zero-Shot Imputation Forgetting Summary (MSE ↓) ===", flush=True)
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    plot_2k_128k(df, pile_base, gen_base)
    plot_0_128k(df, pile_base, gen_base)


def plot_2k_128k(df: pd.DataFrame, pile_base: dict, gen_base: dict):
    """Zoomed 2k..128k plot (linear y-axis) matching Large plot style."""
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    C_CPT4 = "#E69F00"  # CPT lr=1e-4 (sensitivity, warm amber)
    C_CPT3 = "#D55E00"  # CPT lr=1e-3 (main warm start, deep orange)
    C_SCR  = "#0072B2"  # Scratch lr=1e-3 (cold start, deep blue)
    C_VL   = "#64748b"  # Vanilla Large ref

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "axes.labelcolor": INK, "text.color": INK,
    })

    x_labels = ["2k", "4k", "8k", "16k", "32k", "64k", "128k"]
    xpos = {n: i for i, n in enumerate(BUDGETS)}
    van_s = df[df["label"] == "vanilla_small"].iloc[0]
    van_l = pd.read_csv(LARGE_SUM).query("label == 'vanilla_large'").iloc[0] if LARGE_SUM.exists() else None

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
        ("cpt_lr1e-4", "Small CPT lr=1e-4 (s0)", C_CPT4, "o"),
        ("cpt_lr1e-3", "Small CPT lr=1e-3 (s0)", C_CPT3, "D"),
        ("scratch_lr1e-3", "Small Scratch lr=1e-3 (s0)", C_SCR, "s"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.8), facecolor="white")
    axes = axes.ravel()
    main_df = df[df["stage"] == "main"]

    for idx, (col, title, lin_ref) in enumerate(panels):
        ax = axes[idx]
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if van_l is not None:
            ax.axhline(
                float(van_l[col]), color=C_VL, ls="--", lw=1.0,
                label="Vanilla Large N=0 (ref)" if idx == 0 else None, zorder=1,
            )
        if lin_ref is not None:
            ax.axhline(
                lin_ref, color="#94a3b8", ls=":", lw=1.0,
                label="Linear interp" if idx == 0 else None, zorder=1,
            )
        for arm_key, arm_label, color, mk in arm_specs:
            sub = main_df[main_df["arm"] == arm_key].sort_values("N")
            if sub.empty:
                continue
            xs = [xpos[int(n)] for n in sub["N"]]
            ys = [float(v) for v in sub[col]]
            ax.plot(
                xs, ys, color=color, marker=mk, ms=5.8, lw=1.9,
                markeredgecolor="white", markeredgewidth=0.9,
                label=arm_label if idx == 0 else None, zorder=3,
            )
        ax.set_xticks(range(len(BUDGETS)), x_labels)
        ax.set_title(f"{title}  [van_S={float(van_s[col]):.2f}]")
        if idx % 3 == 0:
            ax.set_ylabel("Masked MSE ↓")
        if idx >= 6:
            ax.set_xlabel("Pretraining budget (steps)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle(
        "MOMENT-1-Small Catastrophic Forgetting Check (2k–128k, Linear Y) — Zero-Shot Imputation (Pile + General 3, MSE ↓)",
        fontsize=12.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"forgetting_curves_small_2k_128k.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {OUT / 'forgetting_curves_small_2k_128k.png'} and .pdf", flush=True)


def plot_0_128k(df: pd.DataFrame, pile_base: dict, gen_base: dict):
    """Full 0..128k trajectory including early probe steps (25..1k) on log-y axis."""
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    C_CPT4 = "#E69F00"  # CPT lr=1e-4 (sensitivity, warm amber)
    C_CPT3 = "#D55E00"  # CPT lr=1e-3 (main warm start, deep orange)
    C_SCR  = "#0072B2"  # Scratch lr=1e-3 (cold start, deep blue)
    C_VAN  = "#334155"

    all_steps = [0] + PROBE_STEPS + BUDGETS
    x_labels = ["0", "25", "50", "100", "200", "500", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k"]
    xpos = {n: i for i, n in enumerate(all_steps)}
    van_s = df[df["label"] == "vanilla_small"].iloc[0]

    panels = [
        ("pile_loss", "Time Series Pile (All)"),
        ("general3_geomean", "General 3 Geomean"),
        ("pile_anomaly", "Pile: Anomaly"),
        ("ETTh1", "ETTh1 (General)"),
        ("weather", "Weather (General)"),
        ("exchange_rate", "Exchange Rate (General)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), facecolor="white")
    axes = axes.ravel()

    for idx, (col, title) in enumerate(panels):
        ax = axes[idx]
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axvline(6.5, color="#cbd5e1", ls=":", lw=1.0)  # boundary between probe (stable) and main (WSD decay)
        van_y = float(van_s[col])

        for arm_key, arm_label, color, mk, include_0 in [
            ("cpt_lr1e-4", "Small CPT lr=1e-4 (s0)", C_CPT4, "o", True),
            ("cpt_lr1e-3", "Small CPT lr=1e-3 (s0)", C_CPT3, "D", True),
            ("scratch_lr1e-3", "Small Scratch lr=1e-3 (s0)", C_SCR, "s", False),
        ]:
            sub = df[df["arm"] == arm_key].sort_values("N")
            if sub.empty:
                continue
            xs = ([0] if include_0 else []) + [xpos[int(n)] for n in sub["N"]]
            ys = ([van_y] if include_0 else []) + [float(v) for v in sub[col]]
            ax.plot(
                xs, ys, color=color, marker=mk, ms=4.8, lw=1.8,
                markeredgecolor="white", markeredgewidth=0.7,
                label=arm_label if idx == 0 else None, zorder=3,
            )
        ax.scatter([0], [van_y], color=C_VAN, marker="*", s=100, zorder=5, label="Vanilla Small (N=0)" if idx == 0 else None)
        ax.set_yscale("log")
        ax.set_xticks(range(len(all_steps)), x_labels, fontsize=8)
        ax.set_title(title)
        if idx % 3 == 0:
            ax.set_ylabel("Masked MSE ↓ (log scale)")
        if idx >= 3:
            ax.set_xlabel("Step (0–1k: stable probe | 2k–128k: WSD decay)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(
        "MOMENT-1-Small Early Recovery & Long-Budget Trajectory (0–128k, Log Y) — Zero-Shot Imputation",
        fontsize=12.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"forgetting_curves_small_0_128k.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {OUT / 'forgetting_curves_small_0_128k.png'} and .pdf", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    PER_CKPT.mkdir(parents=True, exist_ok=True)
    entries = discover_checkpoints(include_probe=not args.no_probe)
    print(f"[plan] Discovered {len(entries)} checkpoints", flush=True)

    if not args.summary_only:
        todo = [e for e in entries if not (PER_CKPT / f"{e['label']}.npz").exists()]
        if todo:
            device = torch.device("cuda")
            datasets = load_eval_datasets_to_gpu(device)
            model, raw_enc, comp_enc, vanilla_sd = build_fast_small_skeleton(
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
                    f"[{i:2d}/{len(todo)}] {e['label']:26s}  pile:{p_mse:.4f}  {g_str}  "
                    f"({t_tot:.1f}s, load={t_load:.1f}s)",
                    flush=True,
                )
                if e["label"] == "vanilla_small":
                    verify_equivalence("vanilla_small", res, "vanilla_small")
                elif e["label"] == "A1_s0_lr1e-3_N64000":
                    verify_equivalence("A1_s0_lr1e-3_N64000", res, "a1_small_64k")
            print(f"[done] Evaluated {len(todo)} checkpoints in {time.time() - t_all:.1f}s", flush=True)
        else:
            print("[plan] All discovered checkpoints already evaluated.", flush=True)

    summarize_and_plot(entries)


if __name__ == "__main__":
    main()
