#!/usr/bin/env python3
"""Large CPT lr=1e-5 vs Large CPT lr=3e-4 vs Large Scratch lr=3e-4 (s0/s1/s2).

(a) 7-task mean relative gain (%) vs vanilla MOMENT-1-large, by budget
(b) pretraining full-val loss vs step (stable + decay end points)
(c) per-task relative gain (%) small multiples
Missing evals (e.g. still running) are skipped.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results"
RUNS = HERE / "runs"
VAN_CSV = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval/results/comparison_vs_vanilla.csv")
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TASKS = [
    ("tep",               "TEP (F1↑)",              +1, "eval_tuned", "macro_f1"),
    ("sk_chemical",       "SK Chemical (F1↑)",      +1, "eval_tuned", "macro_f1"),
    ("hydraulic_system",  "Hydraulic (F1↑)",        +1, "eval_tuned", "macro_f1"),
    ("turning_chatter",   "Turning Chatter (F1↑)",  +1, "tc",         "chunk_fw"),
    ("samyang",           "Samyang (MSE↓)",         -1, "eval_tuned", "mse"),
    ("coal_fired_boiler", "Coal Boiler (MSE↓)",     -1, "eval_tuned", "mse"),
    ("mcmaster",          "McMaster (MAE↓)",        -1, "mcmaster",   "cell_macro_mae"),
]
BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
B_LABELS = ["2k", "4k", "8k", "16k", "32k", "64k", "128k"]

# Okabe-Ito warm/cold palette: Warm start (CPT) = Orange/Amber, Cold start (Scratch) = Blue
C_CPT5 = "#E69F00"   # CPT lr=1e-5 (sensitivity, warm amber)
C_SCR  = "#0072B2"   # Scratch lr=3e-4 (cold start, deep blue)
C_CPT3 = "#D55E00"   # CPT lr=3e-4 (main warm start, deep orange)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

ARMS = {
    "cpt5": ("Large CPT lr=1e-5 (s0)", C_CPT5, "o", ["large_cpt_lr1e-5_s0"]),
    "cpt3": ("Large CPT lr=3e-4 (s0)", C_CPT3, "D", ["large_cpt_lr3e-4_s0"]),
    "scr":  ("Large Scratch lr=3e-4 (s0–s2)", C_SCR, "s",
             ["large_scratch_lr3e-4_s0", "large_scratch_lr3e-4_s1", "large_scratch_lr3e-4_s2"]),
}


def load_vanilla():
    df = pd.read_csv(VAN_CSV)
    sub = df[df["size"] == "large"].set_index("task")
    return {t[0]: float(sub.loc[t[0], "vanilla_mean"]) for t in TASKS}


def load_metric(lab, tkey, src, mkey):
    try:
        if src == "eval_tuned":
            vals = []
            for s in (42, 43, 44, 45, 46):
                d = json.loads((ROOT / "eval_tuned" / lab / f"seed_{s}" / tkey / "results.json").read_text())
                v = d.get(mkey)
                if v is None and isinstance(d.get("test"), dict):
                    v = d["test"].get(mkey)
                vals.append(float(v))
            return float(np.mean(vals))
        if src == "tc":
            d = json.loads((ROOT / "turning_chatter" / "oof" / f"emb__{lab}.json").read_text())
            return float(np.mean(d["chunk_fw_reps"]))
        if src == "mcmaster":
            return float(pd.read_csv(ROOT / "mcmaster" / lab / "summary.csv").iloc[0]["cell_macro_mae"])
    except (FileNotFoundError, KeyError, TypeError):
        return None


def gains(prefix, van):
    """{budget: {task: gain%}} only for budgets where all 7 tasks exist."""
    out = {}
    for n in BUDGETS:
        lab = f"{prefix}_N{n}"
        g = {}
        for tkey, _, sgn, src, mkey in TASKS:
            v = load_metric(lab, tkey, src, mkey)
            if v is not None:
                g[tkey] = sgn * (v - van[tkey]) / van[tkey] * 100.0
        if len(g) == len(TASKS):
            out[n] = g
    return out


def load_val(prefix):
    f = RUNS / prefix / "logs" / "val_full.jsonl"
    if not f.exists():
        return [], []
    recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    stable = sorted({r["step"]: r["val_loss"] for r in recs if r["phase"] == "stable"}.items())
    decay = sorted({r["step"]: r["val_loss"] for r in recs if r["phase"].startswith("decay")}.items())
    return stable, decay


def main():
    van = load_vanilla()
    G = {k: [gains(p, van) for p in a[3]] for k, a in ARMS.items()}

    # ---------- console table ----------
    print("7-task mean relative gain (%) vs vanilla")
    rows = []
    for k, (name, *_ , prefixes) in ARMS.items():
        for p, g in zip(prefixes, G[k]):
            for n, d in g.items():
                rows.append({"run": p, "N": n, **{t: d[t] for t in d}, "mean7": np.mean(list(d.values()))})
    df = pd.DataFrame(rows)
    print(df.pivot_table(index="run", columns="N", values="mean7").round(2).to_string())
    df.round(3).to_csv(FIG_DIR / "large_cpt_lr_vs_scratch_gains.csv", index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
        "text.color": INK, "axes.titlecolor": INK,
    })
    fig = plt.figure(figsize=(16, 10.5), facecolor="white")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.35, 1.0, 1.0], hspace=0.55, wspace=0.3)
    xpos = {n: i for i, n in enumerate(BUDGETS)}

    def style(ax):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, lw=1.0, ls="--", zorder=1)
        ax.set_xticks(range(len(BUDGETS)), B_LABELS)

    def draw_arm(ax, k, getter, big=False, use_bsf=True):
        name, color, mk, prefixes = ARMS[k]
        ms, lw = (8, 2.2) if big else (5, 1.6)
        if k == "scr":
            per_n = {}
            for p, g in zip(prefixes, G[k]):
                for n, d in g.items():
                    per_n.setdefault(n, []).append(getter(d))
            for p, g in zip(prefixes, G[k]):
                xs = [xpos[n] for n in g]
                ax.scatter(xs, [getter(g[n]) for n in g], color=color, marker=mk, s=(22 if big else 12),
                           alpha=0.30, edgecolor="none", zorder=2)
            ns = sorted(per_n)
            raw_vals = [float(np.mean(per_n[n])) for n in ns]
            xs = [xpos[n] for n in ns]
            if use_bsf:
                bsf_vals = list(np.maximum.accumulate(raw_vals))
                ax.plot(xs, raw_vals, color=color, ls=":", lw=1.2, alpha=0.45, zorder=2)
                ax.plot(xs, bsf_vals, color=color, marker=mk, ms=ms, lw=lw, zorder=3,
                        label=f"{name}, seed mean (BSF)" if big else None,
                        markeredgecolor="white", markeredgewidth=1.2)
                return {n: [v] for n, v in zip(ns, bsf_vals)}
            ax.plot(xs, raw_vals, color=color, marker=mk, ms=ms, lw=lw, zorder=3,
                    label=f"{name}, seed mean" if big else None,
                    markeredgecolor="white", markeredgewidth=1.2)
            return per_n
        g = G[k][0]
        ns = sorted(g)
        xs = [xpos[n] for n in ns]
        raw_vals = [getter(g[n]) for n in ns]
        if use_bsf:
            bsf_vals = list(np.maximum.accumulate(raw_vals))
            ax.plot(xs, raw_vals, color=color, ls=":", lw=1.2, alpha=0.45, zorder=2)
            ax.plot(xs, bsf_vals, color=color, marker=mk, ms=ms + (1 if k == "cpt3" else 0), lw=lw, zorder=4,
                    label=f"{name} (BSF)" if big else None,
                    markeredgecolor="white", markeredgewidth=1.2)
            return {n: [v] for n, v in zip(ns, bsf_vals)}
        ax.plot(xs, raw_vals, color=color, marker=mk, ms=ms + (1 if k == "cpt3" else 0), lw=lw, zorder=4,
                label=name if big else None, markeredgecolor="white", markeredgewidth=1.2)
        return {n: [v] for n, v in zip(ns, raw_vals)}

    # ---------- (a) 7-task mean ----------
    ax = fig.add_subplot(gs[0, :2])
    style(ax)
    mean7 = lambda d: float(np.mean(list(d.values())))
    res = {k: draw_arm(ax, k, mean7, big=True) for k in ("cpt5", "scr", "cpt3")}
    # direct labels at 32k / 64k / 128k points
    offsets = {
        ("cpt3", 32000): (0, 10, "center"),
        ("cpt3", 64000): (8, 4, "left"),
        ("cpt5", 32000): (-12, -3, "right"),
        ("cpt5", 64000): (0, -15, "center"),
        ("scr", 32000): (0, -15, "center"),
        ("scr", 64000): (8, 2, "left"),
        ("scr", 128000): (8, -2, "left"),
        ("cpt3", 128000): (8, 4, "left"),
    }
    for k in ("cpt5", "scr", "cpt3"):
        for n in (32000, 64000, 128000):
            if n in res[k] and (k, n) in offsets:
                y = float(np.mean(res[k][n]))
                dx, dy, ha = offsets[(k, n)]
                ax.annotate(f"{y:+.2f}%", (xpos[n], y), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, fontsize=9, color=INK, fontweight="bold" if k == "cpt3" else "normal")
    ax.set_xlim(right=ax.get_xlim()[1] + 0.75)
    ax.set_ylim(-4.8, 10.8)
    ax.set_title("(a) 7-task mean relative gain vs vanilla MOMENT-1-large (Best-so-far solid, raw dotted)")
    scr_n = {n: sum(1 for g in G["scr"] if n in g) for n in BUDGETS}
    nseed = {n: c for n, c in scr_n.items() if c > 1}
    if nseed:
        ax.text(0.99, 0.02, "Scratch seed mean: " + ", ".join(f"{B_LABELS[xpos[n]]} n={c}" for n, c in sorted(nseed.items()))
                + "; other budgets s0 only", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_ylabel("relative gain (%)")
    ax.set_xlabel("pretraining budget (steps)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.8)

    # ---------- (b) pretraining val loss ----------
    ax = fig.add_subplot(gs[0, 2:])
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for k in ("cpt5", "scr", "cpt3"):
        name, color, mk, prefixes = ARMS[k]
        for i, p in enumerate(prefixes):
            st, dc = load_val(p)
            if not st:
                continue
            a = 1.0 if (k != "scr" or i == 0) else 0.45
            lab = name if k != "scr" else ("Large Scratch lr=3e-4 s0" if i == 0 else
                                           ("Large Scratch lr=3e-4 s1, s2 (faint)" if i == 1 else None))
            ax.plot([s for s, _ in st], [v for _, v in st], color=color, lw=1.6, alpha=a, marker=mk, ms=3.5,
                    label=lab, zorder=3 if k == "cpt3" else 2)
            if dc:
                ax.scatter([s for s, _ in dc], [v for _, v in dc], color=color, marker="*", s=70, alpha=a,
                           edgecolor="white", linewidth=0.6, zorder=4)
    ax.scatter([], [], color=INK2, marker="*", s=70, label="after decay (budget end)")
    ax.set_xscale("log")
    ticks = [1800, 3600, 7200, 14400, 28800, 57600, 115200]
    ax.set_xticks(ticks, ["1.8k", "3.6k", "7.2k", "14.4k", "28.8k", "57.6k", "115.2k"])
    ax.minorticks_off()
    ax.set_ylim(0.213, 0.28)
    ax.set_title("(b) Pretraining full-val loss (Pile+mfg 65-domain val)")
    ax.set_ylabel("val loss ↓")
    ax.set_xlabel("step (log scale)")
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    # ---------- (c) per-task ----------
    for i, (tkey, tname, *_rest) in enumerate(TASKS):
        ax = fig.add_subplot(gs[1 + i // 4, i % 4])
        style(ax)
        for k in ("cpt5", "scr", "cpt3"):
            draw_arm(ax, k, lambda d, t=tkey: d[t])
        ax.set_title(tname, fontsize=10)
        ax.tick_params(labelsize=8.5)
        if i % 4 == 0:
            ax.set_ylabel("rel. gain (%)")
    # legend cell
    ax = fig.add_subplot(gs[2, 3])
    ax.axis("off")
    for k in ("cpt5", "scr", "cpt3"):
        name, color, mk, _ = ARMS[k]
        ax.plot([], [], color=color, marker=mk, lw=2, ms=7, markeredgecolor="white",
                label=name + (" — line = seed mean,\n  faint = individual seeds" if k == "scr" else ""))
    ax.plot([], [], color=INK2, ls=":", lw=1.2, alpha=0.6, label="raw exact-step trajectory")
    ax.plot([], [], color=INK2, ls="--", lw=1, label="vanilla (0%)")
    ax.legend(loc="center", frameon=False, fontsize=9.2)

    fig.suptitle("MOMENT-1-large (Best-so-far): CPT lr=3e-4 (main) vs CPT lr=1e-5 vs Scratch lr=3e-4",
                 fontsize=13, fontweight="bold", y=0.995)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"large_cpt_lr_vs_scratch.{ext}", dpi=160, bbox_inches="tight")
    print("saved", FIG_DIR / "large_cpt_lr_vs_scratch.png")


if __name__ == "__main__":
    main()
