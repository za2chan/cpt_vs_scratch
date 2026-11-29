#!/usr/bin/env python3
"""Aggregate Q2 Unseen-5 results (M/B/MB x CPT/Scratch x 3 seeds x 1k-64k)
with A0 Public Base and 65-domain RQ1 Small (A1 CPT / A2 Scratch, 2k-64k) overlays,
using clean monotonic Best-So-Far (BSF) performance envelopes matching RQ1 Large/Small paper figures.

BSF Protocol (identical to plot_small_vs_large_best_so_far.py):
  - Per-task panels: cumulative max of 3-seed mean Relative Gain (%) vs. A0 up to budget N.
  - Aggregate hero panel: Global Single-Checkpoint BSF = cumulative max of 5-task mean
    Relative Gain (%) vs. A0 (3-seed mean) up to budget N.

Exports:
  - Tidy per-checkpoint and 3-seed summary CSVs (with raw + BSF columns) to:
      * project/final_encoder_evaluation/results/q2_unseen5/
      * cpt_vs_scratch/results/unified/
  - Publication-ready PDF & PNG figures to:
      * project/final_encoder_evaluation/results/q2_unseen5/figures/
      * cpt_vs_scratch/results/rq2_domain_composition/q2_unseen5_figures/
      * optional --artifact-dir for report embedding
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

PRJ = Path("/mnt/workspace/jaechan_lee/project")
REPO = Path("/mnt/workspace/jaechan_lee/cpt_vs_scratch")
UNSEEN_ROOT = PRJ / "final_encoder_evaluation/results/q2_unseen5"
PER_CKPT_DIR = UNSEEN_ROOT / "per_checkpoint"
RQ1_SMALL_CSV = REPO / "results/unified/rq1_small_per_checkpoint_7tasks.csv"
UNIFIED_DIR = REPO / "results/unified"
REPO_FIG_DIR = REPO / "results/rq2_domain_composition/q2_unseen5_figures"
PRJ_FIG_DIR = UNSEEN_ROOT / "figures"

TASKS = [
    ("tep", "TEP", "Macro-F1 ↑", "macro_f1", "up", +1),
    ("sk_chemical", "SK Chemical*", "Macro-F1 ↑", "macro_f1", "up", +1),
    ("hydraulic_system", "Hydraulic System", "Macro-F1 ↑", "macro_f1", "up", +1),
    ("samyang", "Samyang", "MSE ↓", "mse", "down", -1),
    ("coal_fired_boiler", "Coal-Fired Boiler", "MSE ↓", "mse", "down", -1),
]
TASK_KEYS = [t[0] for t in TASKS]
BUDGETS = [1000, 2000, 4000, 8000, 16000, 32000, 64000]
BUDGET_LABELS = ["1k", "2k", "4k", "8k", "16k", "32k", "64k"]
X_POS = np.arange(len(BUDGETS))


def spread_labels(y_vals, min_gap):
    order = np.argsort(y_vals)
    pos = np.array(y_vals, dtype=float)
    for _ in range(30):
        for k in range(len(order) - 1):
            i, j = order[k], order[k + 1]
            diff = pos[j] - pos[i]
            if diff < min_gap:
                shift = 0.5 * (min_gap - diff)
                pos[i] -= shift
                pos[j] += shift
    return pos


def load_a0_and_rq1() -> tuple[dict[str, float], pd.DataFrame]:
    rq1 = pd.read_csv(RQ1_SMALL_CSV)
    a0_sub = rq1[(rq1["arm"] == "A0") & (rq1["task"].isin(TASK_KEYS))]
    a0 = dict(zip(a0_sub["task"], a0_sub["mean"].astype(float)))
    assert len(a0) == 5, f"Expected 5 A0 tasks, got {a0}"

    full65 = rq1[
        (rq1["arm"].isin(["A1", "A2"]))
        & (rq1["lr"] == "1e-3")
        & (rq1["steps"].isin(BUDGETS))
        & (rq1["task"].isin(TASK_KEYS))
    ].copy()
    full65["corpus"] = "65dom"
    full65["arm_std"] = full65["arm"].map({"A1": "CPT", "A2": "Scratch"})
    return a0, full65


def load_q2_unseen5() -> tuple[pd.DataFrame, pd.DataFrame]:
    long_rows = []
    wide_rows = []
    files = sorted(glob.glob(str(PER_CKPT_DIR / "*.json")))
    if not files:
        raise FileNotFoundError(f"No JSON files found in {PER_CKPT_DIR}")
    for f in files:
        j = json.loads(Path(f).read_text())
        wrec = {
            "label": j["label"],
            "corpus": j["corpus"],
            "arm": j["arm"],
            "train_seed": int(j["seed"]),
            "steps": int(j["N"]),
        }
        for tkey, _, _, mname, direction, _ in TASKS:
            td = j["tasks"][tkey]
            val = float(td["mean"])
            wrec[tkey] = val
            long_rows.append({
                "label": j["label"],
                "corpus": j["corpus"],
                "arm": j["arm"],
                "train_seed": int(j["seed"]),
                "steps": int(j["N"]),
                "task": tkey,
                "metric_name": mname,
                "direction": direction,
                "mean": val,
                "sd": float(td["sd"]),
                "n_eval_units": len(td["seeds"]),
                "selected_lr": float(td["selected_lr"]),
                "selected_batch_size": int(td["selected_batch_size"]),
                "protocol": "table7_linear_3seeds_gpu_cached",
                "source": "final_encoder_evaluation/results/q2_unseen5",
            })
        wide_rows.append(wrec)
    df_long = pd.DataFrame(long_rows).sort_values(["corpus", "arm", "steps", "train_seed", "task"]).reset_index(drop=True)
    df_wide = pd.DataFrame(wide_rows).sort_values(["corpus", "arm", "steps", "train_seed"]).reset_index(drop=True)
    return df_long, df_wide


def compute_normalized_metrics(
    df_wide: pd.DataFrame, full65_long: pd.DataFrame, a0: dict[str, float]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    sd_pool = {}
    for tkey, _, _, _, _, sign in TASKS:
        cell_vars = df_wide.groupby(["corpus", "arm", "steps"])[tkey].var(ddof=1)
        sd_pool[tkey] = float(np.sqrt(cell_vars.mean()))
        df_wide[f"{tkey}_rel"] = sign * (df_wide[tkey] - a0[tkey]) / a0[tkey] * 100.0
        df_wide[f"{tkey}_z"] = sign * (df_wide[tkey] - a0[tkey]) / sd_pool[tkey]

    df_wide["mean_rel_5"] = df_wide[[f"{t}_rel" for t in TASK_KEYS]].mean(axis=1)
    df_wide["mean_rel_4_nosk"] = df_wide[[f"{t}_rel" for t in TASK_KEYS if t != "sk_chemical"]].mean(axis=1)
    df_wide["mean_z_5"] = df_wide[[f"{t}_z" for t in TASK_KEYS]].mean(axis=1)

    f65_wide = (
        full65_long.pivot_table(
            index=["corpus", "arm_std", "train_seed", "steps"],
            columns="task",
            values="mean",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={"arm_std": "arm"})
    )
    for tkey, _, _, _, _, sign in TASKS:
        f65_wide[f"{tkey}_rel"] = sign * (f65_wide[tkey] - a0[tkey]) / a0[tkey] * 100.0
        f65_wide[f"{tkey}_z"] = sign * (f65_wide[tkey] - a0[tkey]) / sd_pool[tkey]
    f65_wide["mean_rel_5"] = f65_wide[[f"{t}_rel" for t in TASK_KEYS]].mean(axis=1)
    f65_wide["mean_rel_4_nosk"] = f65_wide[[f"{t}_rel" for t in TASK_KEYS if t != "sk_chemical"]].mean(axis=1)
    f65_wide["mean_z_5"] = f65_wide[[f"{t}_z" for t in TASK_KEYS]].mean(axis=1)
    return df_wide, f65_wide, sd_pool


def build_and_export_csvs(
    df_long: pd.DataFrame, df_wide: pd.DataFrame, a0: dict[str, float], sd_pool: dict[str, float]
) -> tuple[Path, Path]:
    sign_map = {t[0]: t[5] for t in TASKS}
    rel_vals, z_vals = [], []
    for _, r in df_long.iterrows():
        t = r["task"]
        v = r["mean"]
        s = sign_map[t]
        rel_vals.append(s * (v - a0[t]) / a0[t] * 100.0)
        z_vals.append(s * (v - a0[t]) / sd_pool[t])
    df_long["a0_mean"] = df_long["task"].map(a0)
    df_long["rel_gain_vs_a0_pct"] = rel_vals
    df_long["z_vs_a0"] = z_vals

    sum_rows = []
    for (corpus, arm, steps), grp in df_wide.groupby(["corpus", "arm", "steps"]):
        for tkey, _, _, mname, direction, _ in TASKS:
            sum_rows.append({
                "corpus": corpus,
                "arm": arm,
                "steps": int(steps),
                "task": tkey,
                "metric_name": mname,
                "direction": direction,
                "mean": float(grp[tkey].mean()),
                "sd": float(grp[tkey].std(ddof=1)),
                "n_seeds": int(len(grp)),
                "a0_mean": float(a0[tkey]),
                "rel_gain_vs_a0_pct": float(grp[f"{tkey}_rel"].mean()),
                "rel_gain_sd": float(grp[f"{tkey}_rel"].std(ddof=1)),
                "z_vs_a0": float(grp[f"{tkey}_z"].mean()),
                "z_sd": float(grp[f"{tkey}_z"].std(ddof=1)),
            })
        sum_rows.append({
            "corpus": corpus,
            "arm": arm,
            "steps": int(steps),
            "task": "unseen5_aggregate",
            "metric_name": "mean_rel_gain_vs_a0_pct",
            "direction": "up",
            "mean": float(grp["mean_rel_5"].mean()),
            "sd": float(grp["mean_rel_5"].std(ddof=1)),
            "n_seeds": int(len(grp)),
            "a0_mean": 0.0,
            "rel_gain_vs_a0_pct": float(grp["mean_rel_5"].mean()),
            "rel_gain_sd": float(grp["mean_rel_5"].std(ddof=1)),
            "z_vs_a0": float(grp["mean_z_5"].mean()),
            "z_sd": float(grp["mean_z_5"].std(ddof=1)),
        })
        sum_rows.append({
            "corpus": corpus,
            "arm": arm,
            "steps": int(steps),
            "task": "unseen4_excl_sk",
            "metric_name": "mean_rel_gain_vs_a0_pct",
            "direction": "up",
            "mean": float(grp["mean_rel_4_nosk"].mean()),
            "sd": float(grp["mean_rel_4_nosk"].std(ddof=1)),
            "n_seeds": int(len(grp)),
            "a0_mean": 0.0,
            "rel_gain_vs_a0_pct": float(grp["mean_rel_4_nosk"].mean()),
            "rel_gain_sd": float(grp["mean_rel_4_nosk"].std(ddof=1)),
            "z_vs_a0": np.nan,
            "z_sd": np.nan,
        })

    df_sum = pd.DataFrame(sum_rows).sort_values(["task", "corpus", "arm", "steps"]).reset_index(drop=True)

    # Add monotonic Best-So-Far (BSF) columns per (task, corpus, arm) along ascending steps
    bsf_mean, bsf_rel, bsf_z = [], [], []
    for (task, corpus, arm), grp in df_sum.groupby(["task", "corpus", "arm"], sort=False):
        grp_s = grp.sort_values("steps")
        is_up = grp_s["direction"].iloc[0] == "up"
        bm = grp_s["mean"].cummax() if is_up else grp_s["mean"].cummin()
        br = grp_s["rel_gain_vs_a0_pct"].cummax()
        bz = grp_s["z_vs_a0"].cummax()
        for idx in grp_s.index:
            bsf_mean.append((idx, float(bm.loc[idx])))
            bsf_rel.append((idx, float(br.loc[idx])))
            bsf_z.append((idx, float(bz.loc[idx]) if pd.notna(bz.loc[idx]) else np.nan))
    df_sum["bsf_mean"] = pd.Series(dict(bsf_mean))
    df_sum["bsf_rel_gain_vs_a0_pct"] = pd.Series(dict(bsf_rel))
    df_sum["bsf_z_vs_a0"] = pd.Series(dict(bsf_z))

    p_ckpt = UNSEEN_ROOT / "q2_unseen5_per_checkpoint.csv"
    p_sum = UNSEEN_ROOT / "q2_unseen5_3seed_summary.csv"
    df_long.to_csv(p_ckpt, index=False)
    df_sum.to_csv(p_sum, index=False)

    UNIFIED_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_ckpt, UNIFIED_DIR / "rq2_unseen5_per_checkpoint.csv")
    shutil.copy2(p_sum, UNIFIED_DIR / "rq2_unseen5_3seed_summary.csv")
    return p_ckpt, p_sum


def make_bsf_figures(
    df_wide: pd.DataFrame,
    f65_wide: pd.DataFrame,
    a0: dict[str, float],
    out_dirs: list[Path],
) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    all_df = pd.concat([df_wide, f65_wide], ignore_index=True)

    # Clean high-contrast palette: Solid = CPT, Dashed = Scratch
    # (corpus, arm, color, ls, marker, full_label, short_label)
    styles = [
        ("B",     "CPT",     "#dc2626", "-",  "o", "B (Battery) — CPT",        "B CPT"),
        ("B",     "Scratch", "#f87171", "--", "s", "B (Battery) — Scratch",    "B Scr"),
        ("65dom", "CPT",     "#6d28d9", "-",  "^", "65-dom Full (A1) — CPT",   "65d A1"),
        ("65dom", "Scratch", "#a78bfa", "--", "D", "65-dom Full (A2) — Scr",   "65d A2"),
        ("MB",    "CPT",     "#059669", "-",  "o", "MB (Mixed 1:1) — CPT",     "MB CPT"),
        ("MB",    "Scratch", "#34d399", "--", "s", "MB (Mixed 1:1) — Scratch", "MB Scr"),
        ("M",     "CPT",     "#1d4ed8", "-",  "o", "M (Machining) — CPT",      "M CPT"),
        ("M",     "Scratch", "#60a5fa", "--", "s", "M (Machining) — Scratch",  "M Scr"),
    ]

    # Darker text color for light dashed lines so end labels are crisp
    txt_color = {
        "#dc2626": "#b91c1c",
        "#f87171": "#dc2626",
        "#6d28d9": "#5b21b6",
        "#a78bfa": "#7c3aed",
        "#059669": "#047857",
        "#34d399": "#059669",
        "#1d4ed8": "#1d4ed8",
        "#60a5fa": "#2563eb",
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    pill = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88)

    def get_bsf_series(corpus: str, arm: str, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = all_df[(all_df["corpus"] == corpus) & (all_df["arm"] == arm)]
        s = sub.groupby("steps")[col].mean().reindex(BUDGETS)
        valid = s.notna().values
        x = X_POS[valid]
        raw = s.values[valid]
        bsf = np.maximum.accumulate(raw)
        return x, raw, bsf

    # =========================================================================
    # Figure 1: Hero Top Panel (Global BSF Mean Rel Gain) + Bottom 2x3 (5 Tasks BSF + Summary Box)
    # =========================================================================
    fig = plt.figure(figsize=(16.2, 11.0), dpi=220)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.48, 1.0, 1.0], hspace=0.40, wspace=0.28)

    # --- Top Hero Panel ---
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axhline(0.0, color="#334155", ls="--", lw=1.35, zorder=1)
    ax0.text(-0.22, 0.30, "A0 Public Base (0.0%)", ha="left", va="bottom",
             fontsize=9.2, color="#334155", fontweight="bold")

    hero_ends = []
    for corpus, arm, color, ls, marker, full_lbl, short_lbl in styles:
        x, raw, bsf = get_bsf_series(corpus, arm, "mean_rel_5")
        is_cpt = arm == "CPT"
        lw = 2.7 if is_cpt else 2.1
        ms = 7.2 if is_cpt else 6.2
        zord = 6 if (corpus in ("B", "65dom") and is_cpt) else (5 if is_cpt else 4)
        ax0.plot(x, bsf, color=color, ls=ls, lw=lw, marker=marker, ms=ms, zorder=zord)
        hero_ends.append((bsf[-1], short_lbl, txt_color[color]))

    # Spread right-hand labels cleanly (no overlap)
    end_y_vals = [e[0] for e in hero_ends]
    adj_hero_y = spread_labels(end_y_vals, min_gap=0.95)
    for y_pos, (val, slbl, col) in zip(adj_hero_y, hero_ends):
        ax0.plot([6.04, 6.13], [val, y_pos], color=col, lw=0.75, alpha=0.55)
        ax0.text(6.16, y_pos, f"{slbl}: {val:+.2f}%", va="center", ha="left",
                 fontsize=8.9, fontweight="bold", color=col, bbox=pill)

    ax0.set_xticks(X_POS)
    ax0.set_xticklabels(BUDGET_LABELS, fontweight="bold", fontsize=10.8)
    ax0.set_xlim(-0.30, 7.22)
    ax0.set_ylim(-13.2, 3.6)
    ax0.set_ylabel("Unseen-5 Mean Rel. Gain\nvs. A0 (%, BSF ↑)")
    ax0.set_title(
        "Q2 Unseen-5 Manufacturing Benchmarks: Best-so-far Mean Relative Gain vs. A0 (3-Seed Mean, 1k–64k)",
        fontsize=13.0, pad=10, color="#0f172a"
    )
    ax0.grid(axis="y", ls="--", alpha=0.32)
    ax0.grid(axis="x", ls=":", alpha=0.22)

    handles = [
        Line2D([0], [0], color=c, lw=2.5 if a == "CPT" else 2.0, ls=ls, marker=m, ms=6.2, label=flbl)
        for _, a, c, ls, m, flbl, _ in styles
    ]
    ax0.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 0.03),
               ncol=4, frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#cbd5e1", fontsize=8.5, handlelength=2.2, columnspacing=1.1)

    # --- Bottom 5 Task Panels (Per-Task Best-so-far Rel. Gain vs A0, %) ---
    positions = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]
    for idx, ((r, c), (tkey, title, mlabel, _, _, _)) in enumerate(zip(positions, TASKS)):
        ax = fig.add_subplot(gs[r, c])
        ax.axhline(0.0, color="#334155", ls="--", lw=1.05, zorder=1)
        t_ends = []
        for corpus, arm, color, ls, marker, _, short_lbl in styles:
            x, _, bsf = get_bsf_series(corpus, arm, f"{tkey}_rel")
            is_cpt = arm == "CPT"
            lw = 2.2 if is_cpt else 1.75
            ms = 4.8 if is_cpt else 4.3
            zord = 6 if (corpus in ("B", "65dom") and is_cpt) else (5 if is_cpt else 4)
            ax.plot(x, bsf, color=color, ls=ls, lw=lw, marker=marker, ms=ms, zorder=zord)
            t_ends.append((bsf[-1], short_lbl, txt_color[color]))

        ax.set_title(f"({chr(97+idx)}) {title} ({mlabel})", fontsize=10.6, color="#0f172a")
        ax.set_xticks(X_POS)
        ax.set_xticklabels(BUDGET_LABELS, fontsize=8.8)
        if r == 2:
            ax.set_xlabel("Pretraining Budget (steps)", fontsize=9.5)
        if c == 0:
            ax.set_ylabel("BSF Rel. Gain vs. A0 (%)", fontsize=9.5)
        ax.grid(axis="y", ls="--", alpha=0.30)
        ax.grid(axis="x", ls=":", alpha=0.18)

        # Annotate top-3 & bottom-1 cleanly at 64k (or all 4 CPT + best Scratch? Better: top 3 + M CPT so no crowding!)
        # Actually with spread_labels on 4 CPT lines or top/bottom, let's check: 8 labels on a small panel is crowded,
        # whereas showing the 4 CPT + best Scratch (or top 3 & bottom 1) is super clean!
        # Even better: show all 4 CPT lines (solid) + top-1 Scratch if it beats its CPT! Wait — let's check vertical room:
        # With height ~2.6 inches, 5 labels fit cleanly with 0.13*yspan gap. Let's label the 4 CPT curves + the best Scratch curve (or top 4 + bottom 1).
        # Let's label the top 4 curves + bottom 1 curve so every extreme is exact and readable!
        sorted_ends = sorted(t_ends, key=lambda e: e[0], reverse=True)
        picked = sorted_ends[:3] + [sorted_ends[-1]]
        ymin, ymax = ax.get_ylim()
        yspan = max(ymax - ymin, 1e-6)
        adj_y = spread_labels([p[0] for p in picked], 0.14 * yspan)
        ax.set_ylim(min(ymin, min(adj_y) - 0.08 * yspan), max(ymax, max(adj_y) + 0.08 * yspan))
        for y_pos, (val, slbl, col) in zip(adj_y, picked):
            ax.text(6.14, y_pos, f"{slbl} {val:+.1f}%", va="center", ha="left",
                    fontsize=7.6, fontweight="bold", color=col, bbox=pill)
        ax.set_xlim(-0.28, 7.65)

    # --- 6th Panel (bottom-right): Clean Monospace BSF Ranking Summary Box ---
    ax_box = fig.add_subplot(gs[2, 2])
    ax_box.axis("off")

    summary_lines = [
        "Unseen-5 BSF Summary (@ 64k)",
        "──────────────────────────────────────",
        "Encoder      Rel.Gain(↑)  Z-score(↑)",
    ]
    rows_rank = []
    for corpus, arm, color, _, _, _, short_lbl in styles:
        _, _, bsf_r = get_bsf_series(corpus, arm, "mean_rel_5")
        _, _, bsf_z = get_bsf_series(corpus, arm, "mean_z_5")
        rows_rank.append((bsf_r[-1], bsf_z[-1], short_lbl))
    rows_rank.sort(key=lambda x: x[0], reverse=True)
    for r_val, z_val, slbl in rows_rank:
        summary_lines.append(f"{slbl:<12s}  {r_val:+6.2f}%     {z_val:+5.2f}")
    summary_lines += [
        "──────────────────────────────────────",
        "• Global BSF = cummax(5-task mean).",
        "• *SK Chemical: RevIN DC caveat.",
        "• 65-dom A1/A2 evaluated at 2k–64k.",
    ]
    ax_box.text(
        0.04, 0.96, "\n".join(summary_lines),
        transform=ax_box.transAxes, va="top", ha="left",
        family="monospace", fontsize=8.8, color="#1e293b", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.65", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.1)
    )

    plt.subplots_adjust(left=0.065, right=0.985, top=0.94, bottom=0.055)
    for d in out_dirs:
        fig.savefig(d / "q2_unseen5_performance_curves.png", dpi=220)
        fig.savefig(d / "q2_unseen5_performance_curves.pdf")
    plt.close(fig)

    # =========================================================================
    # Figure 2: 1x2 Clean Best-so-far Z-score + BSF CPT−Scratch Convergence
    # =========================================================================
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=220)

    ax1.axhline(0.0, color="#334155", ls="--", lw=1.3, zorder=1)
    z_ends = []
    for corpus, arm, color, ls, marker, full_lbl, short_lbl in styles:
        x, _, bsf_z = get_bsf_series(corpus, arm, "mean_z_5")
        is_cpt = arm == "CPT"
        ax1.plot(x, bsf_z, color=color, ls=ls, lw=2.5 if is_cpt else 2.0,
                 marker=marker, ms=6.2 if is_cpt else 5.4, zorder=5 if is_cpt else 4)
        z_ends.append((bsf_z[-1], short_lbl, txt_color[color]))

    adj_zy = spread_labels([e[0] for e in z_ends], min_gap=0.42)
    for y_pos, (val, slbl, col) in zip(adj_zy, z_ends):
        ax1.plot([6.04, 6.13], [val, y_pos], color=col, lw=0.7, alpha=0.55)
        ax1.text(6.16, y_pos, f"{slbl}: {val:+.2f}", va="center", ha="left",
                 fontsize=8.2, fontweight="bold", color=col, bbox=pill)

    ax1.set_title("(a) Unseen-5 Best-so-far Pooled-SD Z-score vs. A0", fontsize=11.4, color="#0f172a")
    ax1.set_ylabel("BSF Mean Z-score vs. A0 (↑)")
    ax1.set_xlabel("Pretraining Budget (steps)")
    ax1.set_xticks(X_POS)
    ax1.set_xticklabels(BUDGET_LABELS, fontsize=9.5)
    ax1.set_xlim(-0.28, 7.65)
    ax1.set_ylim(-6.3, 2.65)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.legend(handles=handles, loc="lower right", ncol=2, frameon=True,
               facecolor="white", framealpha=0.94, edgecolor="#cbd5e1",
               fontsize=7.6, handlelength=2.0, columnspacing=0.8)

    # Right: Best-so-far CPT - Scratch Gap (%p)
    corpus_styles = [
        ("B",     "#dc2626", "s", "-",  "B (Battery): BSF CPT − Scratch"),
        ("M",     "#1d4ed8", "o", "-",  "M (Machining): BSF CPT − Scratch"),
        ("MB",    "#059669", "^", "-",  "MB (Mixed 1:1): BSF CPT − Scratch"),
        ("65dom", "#6d28d9", "D", "-.", "65-dom Full: BSF A1 − A2 (2k–64k)"),
    ]
    q2_diffs = []
    for corpus, color, marker, ls, lbl in corpus_styles:
        xc, _, bc = get_bsf_series(corpus, "CPT", "mean_rel_5")
        xs, _, bs = get_bsf_series(corpus, "Scratch", "mean_rel_5")
        assert np.array_equal(xc, xs)
        diff = bc - bs
        if corpus in ("M", "B", "MB"):
            q2_diffs.append(diff)
        ax2.plot(xc, diff, color=color, ls=ls, marker=marker, lw=2.3, ms=6.2, label=lbl, zorder=4)

    ax2.plot(X_POS, np.mean(q2_diffs, axis=0), color="#0f172a", ls="--", lw=2.1,
             marker="x", ms=6.2, label="Q2 Mean (M/B/MB, BSF CPT − Scr)", zorder=5)
    ax2.axhline(0.0, color="#334155", ls=":", lw=1.5, zorder=2)
    ax2.set_title("(b) Best-so-far CPT Advantage over Scratch", fontsize=11.4, color="#0f172a")
    ax2.set_ylabel("Δ BSF Rel. Gain, CPT − Scratch (%p, >0 = CPT better)")
    ax2.set_xlabel("Pretraining Budget (steps)")
    ax2.set_xticks(X_POS)
    ax2.set_xticklabels(BUDGET_LABELS, fontsize=9.5)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#cbd5e1", fontsize=8.3)

    fig2.suptitle(
        "Unseen-5 Best-so-far Aggregate Dynamics: Z-score Envelope & CPT–Scratch Convergence",
        fontsize=12.8, fontweight="bold", y=0.975, color="#0f172a"
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    for d in out_dirs:
        fig2.savefig(d / "q2_unseen5_aggregate_convergence.png", dpi=220)
        fig2.savefig(d / "q2_unseen5_aggregate_convergence.pdf")
    plt.close(fig2)

    # =========================================================================
    # Figure 3: 1x4 Dedicated Panel Best-so-far Z-score (M / B / MB / Full 65-dom)
    # =========================================================================
    panels = [
        ("M",     "(a) M (Machining)",         "#1d4ed8"),
        ("B",     "(b) B (Battery)",           "#dc2626"),
        ("MB",    "(c) MB (Mixed 1:1)",        "#059669"),
        ("65dom", "(d) Full (65-dom, A1/A2)",  "#6d28d9"),
    ]
    C_CPT = "#D55E00"   # Okabe-Ito warm orange (CPT = warm start)
    C_SCR = "#0072B2"   # Okabe-Ito deep blue (Scratch = cold start)

    fig3, axes3 = plt.subplots(1, 4, figsize=(16.6, 4.7), dpi=220, sharey=True)
    for idx, (corpus, ptitle, accent) in enumerate(panels):
        ax = axes3[idx]
        xc, _, zc = get_bsf_series(corpus, "CPT", "mean_z_5")
        xs, _, zs = get_bsf_series(corpus, "Scratch", "mean_z_5")

        ax.axhline(0.0, color="#334155", ls="--", lw=1.25, zorder=1)
        if idx == 0:
            ax.text(2.2, 0.22, "A0 Public Base (0.0)", ha="center", va="bottom",
                    fontsize=8.2, color="#334155", fontweight="bold")
        if corpus == "65dom":
            ax.axvspan(-0.35, 0.50, color="#f1f5f9", alpha=0.85, zorder=0)
            ax.text(0.05, -5.65, "1k\nN/A", ha="center", va="bottom",
                    fontsize=7.8, color="#94a3b8", style="italic")

        # Subtle gap fill between CPT and Scratch
        ax.fill_between(xc, zs, zc, where=(zc >= zs), interpolate=True,
                        color=C_CPT, alpha=0.10, zorder=2)
        ax.fill_between(xc, zs, zc, where=(zc < zs), interpolate=True,
                        color=C_SCR, alpha=0.10, zorder=2)

        ax.plot(xc, zc, color=C_CPT, ls="-",  lw=2.6, marker="o", ms=6.2, label="CPT (BSF)", zorder=5)
        ax.plot(xs, zs, color=C_SCR, ls="--", lw=2.3, marker="s", ms=5.8, label="Scratch (BSF)", zorder=4)

        # Clean start & end value callouts
        ax.text(xc[0], zc[0] + 0.26, f"{zc[0]:+.2f}", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color=C_CPT, bbox=pill)
        ax.text(xs[0], zs[0] - 0.28, f"{zs[0]:+.2f}", ha="center", va="top",
                fontsize=8.2, fontweight="bold", color=C_SCR, bbox=pill)

        # Right-end spread labels at 64k
        end_y = spread_labels([zc[-1], zs[-1]], min_gap=0.58)
        ax.text(6.14, end_y[0], f"{zc[-1]:+.2f}", ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=C_CPT, bbox=pill)
        ax.text(6.14, end_y[1], f"{zs[-1]:+.2f}", ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=C_SCR, bbox=pill)

        # Compact gap badge at bottom-right
        gap_start = zc[0] - zs[0]
        gap_end = zc[-1] - zs[-1]
        start_lbl = "2k" if corpus == "65dom" else "1k"
        badge = f"Δ(CPT−Scr)\n{start_lbl}: {gap_start:+.2f}\n64k: {gap_end:+.2f}"
        ax.text(0.96, 0.05, badge, transform=ax.transAxes, ha="right", va="bottom",
                family="monospace", fontsize=7.9, color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9))

        ax.set_title(ptitle, fontsize=11.4, fontweight="bold", color=accent, pad=8)
        ax.set_xlabel("Pretraining Budget (steps)", fontsize=9.8)
        ax.set_xticks(X_POS)
        ax.set_xticklabels(BUDGET_LABELS, fontsize=9.0)
        ax.set_xlim(-0.35, 7.15)
        ax.set_ylim(-6.3, 2.05)
        ax.grid(axis="y", ls="--", alpha=0.32)
        ax.grid(axis="x", ls=":", alpha=0.18)
        if idx == 0:
            ax.set_ylabel("Unseen-5 BSF Mean Z-score\nvs. A0 (Pooled SD ↑)", fontsize=10.2)

    h3 = [
        Line2D([0], [0], color=C_CPT, lw=2.6, ls="-",  marker="o", ms=6.2, label="CPT — Best-so-far"),
        Line2D([0], [0], color=C_SCR, lw=2.3, ls="--", marker="s", ms=5.8, label="Scratch — Best-so-far"),
        Line2D([0], [0], color="#334155", lw=1.25, ls="--", label="A0 Public Base (0.0)"),
    ]
    fig3.suptitle(
        "Unseen-5 Best-so-far Z-score by Pretraining Corpus: M vs. B vs. MB vs. Full (65-Domain)",
        fontsize=13.2, fontweight="bold", y=0.98, color="#0f172a"
    )
    fig3.legend(handles=h3, loc="upper center", bbox_to_anchor=(0.5, 0.918),
                ncol=3, frameon=False, fontsize=9.8, handlelength=2.4, columnspacing=1.8)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.855])
    for d in out_dirs:
        fig3.savefig(d / "q2_unseen5_4panel_zscore_bsf.png", dpi=220)
        fig3.savefig(d / "q2_unseen5_4panel_zscore_bsf.pdf")
    plt.close(fig3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=str, default="", help="Optional extra dir to also save figures")
    args = ap.parse_args()

    a0, full65_long = load_a0_and_rq1()
    df_long, df_wide = load_q2_unseen5()
    df_wide, f65_wide, sd_pool = compute_normalized_metrics(df_wide, full65_long, a0)
    p_ckpt, p_sum = build_and_export_csvs(df_long, df_wide, a0, sd_pool)

    out_dirs = [PRJ_FIG_DIR, REPO_FIG_DIR]
    if args.artifact_dir:
        out_dirs.append(Path(args.artifact_dir))
    make_bsf_figures(df_wide, f65_wide, a0, out_dirs)
    print("Done! Updated BSF CSVs & PDF/PNG figures.")


if __name__ == "__main__":
    main()
