#!/usr/bin/env python3
"""
Paper-draft Hero Figure for MOMENT-1-Small (65-domain Manufacturing, 3 Seeds):
Best-so-Far Absolute Performance (z-score vs. Vanilla MOMENT-Small A0 = 0.0)
showing both Pooled Mean z (Panel A) and Median z (Panel B), with:
  - Single-Checkpoint Best-so-Far (solid lines)
  - Raw exact-step trajectories (faded dotted lines)
  - 95% block-bootstrap significance markers for CPT vs. Scratch Best-so-Far
  - 2x compute efficiency callout (CPT@32k vs Scratch@64k)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CSV_PATH = Path("/mnt/workspace/jaechan_lee/project/turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task/summary_7mfg_2k_to_128k_q2tc.csv")
OUT_DIR = Path("/mnt/workspace/jaechan_lee/project/turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task")
BSF_DATA = json.loads((OUT_DIR / "best_so_far_results_q2tc.json").read_text())

df = pd.read_csv(CSV_PATH)
seed_sd = BSF_DATA["seed_sd"]
BUDGETS = BSF_DATA["budgets"]
BUDGET_LABELS = ["2k", "4k", "8k", "16k", "32k", "64k", "128k"]
TASKS = BSF_DATA["tasks"]
X_POS = np.arange(len(BUDGETS))

df["z_a1"] = df.apply(lambda r: r["A1_vs_A0"] / seed_sd[r["task"]], axis=1)
df["z_a2"] = df.apply(lambda r: r["A2_vs_A0"] / seed_sd[r["task"]], axis=1)

# Build (7 tasks x 7 budgets) matrices
Z1 = np.zeros((len(TASKS), len(BUDGETS)))
Z2 = np.zeros((len(TASKS), len(BUDGETS)))
for ti, t in enumerate(TASKS):
    sub = df[df["task"] == t].sort_values("N")
    Z1[ti] = sub["z_a1"].values
    Z2[ti] = sub["z_a2"].values

# Raw mean & median across 7 tasks
raw_mean_a1 = Z1.mean(axis=0)
raw_mean_a2 = Z2.mean(axis=0)
raw_med_a1 = np.median(Z1, axis=0)
raw_med_a2 = np.median(Z2, axis=0)

# Global Single-Checkpoint Best-so-Far:
#   Panel A: selected by Pooled Mean z <= B
#   Panel B: selected by Median z <= B (symmetric rule for CPT & Scratch)
glob_mean_a1 = np.maximum.accumulate(raw_mean_a1)
glob_mean_a2 = np.maximum.accumulate(raw_mean_a2)
glob_med_a1 = np.maximum.accumulate(raw_med_a1)
glob_med_a2 = np.maximum.accumulate(raw_med_a2)

# Per-task Best-so-Far median & mean
pt_Z1 = np.maximum.accumulate(Z1, axis=1)
pt_Z2 = np.maximum.accumulate(Z2, axis=1)
pt_mean_a1 = pt_Z1.mean(axis=0)
pt_mean_a2 = pt_Z2.mean(axis=0)
pt_med_a1 = np.median(pt_Z1, axis=0)
pt_med_a2 = np.median(pt_Z2, axis=0)

# Bootstrap significance of CPT vs Scratch (Global BSF) from best_so_far_results.json
glob_sig = [r["sig"] for r in BSF_DATA["global_bsf"]]
glob_diff_z = [r["z"] for r in BSF_DATA["global_bsf"]]

print("=== MOMENT-1-Small (3 Seeds): Pooled Mean z & Median z vs Vanilla A0 ===")
print(f"{'Budget':>6s} | {'Mean CPT':>8s} {'Mean Scr':>8s} {'Δz(Sig)':>9s} | {'Med CPT':>8s} {'Med Scr':>8s} | {'PT-Med CPT':>10s} {'PT-Med Scr':>10s}")
for i, lbl in enumerate(BUDGET_LABELS):
    s = "*" if glob_sig[i] else " "
    print(f"≤{lbl:>5s} | {glob_mean_a1[i]:+8.2f} {glob_mean_a2[i]:+8.2f} {glob_diff_z[i]:+8.2f}{s} | "
          f"{glob_med_a1[i]:+8.2f} {glob_med_a2[i]:+8.2f} | {pt_med_a1[i]:+10.2f} {pt_med_a2[i]:+10.2f}")

# Plot styling (clean academic paper style: Warm Orange = CPT, Cold Blue = Scratch)
C_CPT = "#D55E00"
C_SCR = "#0072B2"
C_A0 = "#334155"
C_BG_CPT = "#FFF7ED"
C_BG_PAR = "#F3F4F6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.2,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.2,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7), sharey=True, gridspec_kw={"wspace": 0.12})

for ax in (ax1, ax2):
    ax.axvspan(-0.5, 4.5, color=C_BG_CPT, alpha=0.55, zorder=0)
    ax.axvspan(4.5, 6.5, color=C_BG_PAR, alpha=0.75, zorder=0)
    ax.axvline(4.5, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax.axhline(0.0, color=C_A0, linestyle="--", linewidth=1.35, zorder=1.5)
    ax.grid(True, linestyle="--", alpha=0.30, zorder=0)

# --- Panel A: Pooled Mean z (Single-Checkpoint Best-so-Far) ---
ax1.plot(X_POS, raw_mean_a1, color=C_CPT, linestyle=":", linewidth=1.7, alpha=0.55, marker="o", markersize=4.5, zorder=2.5)
ax1.plot(X_POS, raw_mean_a2, color=C_SCR, linestyle=":", linewidth=1.7, alpha=0.55, marker="s", markersize=4.5, zorder=2.5)
ax1.plot(X_POS, glob_mean_a1, color=C_CPT, linewidth=2.8, marker="o", markersize=8.2, zorder=4)
ax1.plot(X_POS, glob_mean_a2, color=C_SCR, linewidth=2.8, marker="s", markersize=7.6, zorder=4)

# Value labels + significance stars at top for CPT > Scratch (95% CI)
for i in range(len(BUDGETS)):
    # CPT label
    dy1 = 0.14 if i != 1 else 0.18
    ax1.text(X_POS[i], glob_mean_a1[i] + dy1, f"{glob_mean_a1[i]:+.2f}", ha="center", va="bottom",
             fontsize=9.5, fontweight="bold", color=C_CPT)
    # Scratch label
    if i < 5:
        ax1.text(X_POS[i], glob_mean_a2[i] - 0.16, f"{glob_mean_a2[i]:+.2f}", ha="center", va="top",
                 fontsize=9.5, fontweight="bold", color=C_SCR)
    else:
        # At 64k and 128k, glob_mean_a2 = +0.80 sits right on top of glob_mean_a1 = +0.81
        ax1.text(X_POS[i], glob_mean_a2[i] - 0.18, f"{glob_mean_a2[i]:+.2f}", ha="center", va="top",
                 fontsize=9.5, fontweight="bold", color=C_SCR)
    # Significance badge near top of regime
    if glob_sig[i]:
        ax1.text(X_POS[i], 1.85, "*", ha="center", va="center", fontsize=14, fontweight="bold", color=C_CPT)
    else:
        ax1.text(X_POS[i], 1.85, "ns", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#64748B")

# Raw drop label at 128k (only if distinct from BSF)
if abs(raw_mean_a1[6] - glob_mean_a1[6]) > 0.03:
    ax1.text(5.85, raw_mean_a1[6] - 0.16, f"raw {raw_mean_a1[6]:+.2f}", ha="right", va="top",
             fontsize=8.2, color=C_CPT, alpha=0.85)

ax1.text(2.0, 2.16, "Low–Mid Budget (* 95% CI > 0)", ha="center", va="top",
         fontsize=9.3, fontweight="bold", color=C_CPT)
ax1.text(5.5, 2.16, "Parity (ns)", ha="center", va="top",
         fontsize=9.3, fontweight="bold", color="#475569")

ax1.set_title("(A) Pooled Mean z-Score (7-Task Mean)\n[Single-Checkpoint Best-so-Far vs. Vanilla A0]", pad=10)
ax1.set_ylabel("Standardized Score vs. Vanilla MOMENT-Small (z)\n[Higher = Better, 0.0 = Vanilla MOMENT-Small]")
ax1.set_xlabel("Max Pretraining Budget B (Steps, Batch 2048, Seq 512)")
ax1.set_xticks(X_POS)
ax1.set_xticklabels([f"≤{l}" for l in BUDGET_LABELS], fontweight="bold")
ax1.set_xlim(-0.45, 6.45)
ax1.set_ylim(-3.55, 2.30)

handles_a = [
    Line2D([0], [0], color=C_CPT, marker="o", lw=2.8, markersize=7.5, label="CPT (A1) Best-so-Far (n ≤ B)"),
    Line2D([0], [0], color=C_SCR, marker="s", lw=2.8, markersize=7.0, label="Scratch (A2) Best-so-Far (n ≤ B)"),
    Line2D([0], [0], color=C_CPT, marker="o", lw=1.6, ls=":", alpha=0.65, markersize=4.5, label="Raw CPT / Scratch (at exact step B)"),
    Line2D([0], [0], color=C_A0, lw=1.4, ls="--", label="Vanilla MOMENT-Small (A0 = 0.0)"),
]
ax1.legend(handles=handles_a, loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.8)

# --- Panel B: Median z-Score across 7 Tasks (Median-Selected Best-so-Far) ---
ax2.plot(X_POS, raw_med_a1, color=C_CPT, linestyle=":", linewidth=1.7, alpha=0.55, marker="o", markersize=4.5, zorder=2.5)
ax2.plot(X_POS, raw_med_a2, color=C_SCR, linestyle=":", linewidth=1.7, alpha=0.55, marker="s", markersize=4.5, zorder=2.5)
ax2.plot(X_POS, glob_med_a1, color=C_CPT, linewidth=2.8, marker="o", markersize=8.2, zorder=4)
ax2.plot(X_POS, glob_med_a2, color=C_SCR, linewidth=2.8, marker="s", markersize=7.6, zorder=4)
ax2.fill_between(X_POS, glob_med_a2, glob_med_a1, where=(glob_med_a1 >= glob_med_a2),
                 interpolate=True, color=C_CPT, alpha=0.10, zorder=2)

for i in range(len(BUDGETS)):
    dy1 = 0.16 if i != 6 else 0.18
    ax2.text(X_POS[i], glob_med_a1[i] + dy1, f"{glob_med_a1[i]:+.2f}", ha="center", va="bottom",
             fontsize=9.5, fontweight="bold", color=C_CPT)
    dy2 = -0.18 if i != 6 else -0.20
    ax2.text(X_POS[i], glob_med_a2[i] + dy2, f"{glob_med_a2[i]:+.2f}", ha="center", va="top",
             fontsize=9.5, fontweight="bold", color=C_SCR)

# Raw drop label at 128k for CPT (only if distinct from BSF)
if abs(raw_med_a1[6] - glob_med_a1[6]) > 0.03:
    ax2.text(6.02, raw_med_a1[6] - 0.14, f"raw {raw_med_a1[6]:+.2f}", ha="right", va="top",
             fontsize=8.4, color=C_CPT, alpha=0.85)

ax2.set_title("(B) Median z-Score across 7 Tasks (Robustness Check)\n[Median-Selected Best-so-Far vs. Vanilla A0]", pad=10)
ax2.set_xlabel("Max Pretraining Budget B (Steps, Batch 2048, Seq 512)")
ax2.set_xticks(X_POS)
ax2.set_xticklabels([f"≤{l}" for l in BUDGET_LABELS], fontweight="bold")
ax2.set_xlim(-0.45, 6.45)

handles_b = [
    Line2D([0], [0], color=C_CPT, marker="o", lw=2.8, markersize=7.5, label="CPT (A1) Best-so-Far Median z (n ≤ B)"),
    Line2D([0], [0], color=C_SCR, marker="s", lw=2.8, markersize=7.0, label="Scratch (A2) Best-so-Far Median z (n ≤ B)"),
    Line2D([0], [0], color=C_CPT, marker="o", lw=1.6, ls=":", alpha=0.65, markersize=4.5, label="Raw CPT / Scratch Median z"),
    Line2D([0], [0], color=C_A0, lw=1.4, ls="--", label="Vanilla MOMENT-Small (A0 = 0.0)"),
]
ax2.legend(handles=handles_b, loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.8)

fig.suptitle("MOMENT-1-Small (3 Seeds): Best-so-Far Absolute Performance — Pooled Mean z vs. Median z (7 Manufacturing Tasks)",
             fontsize=13.6, fontweight="bold", y=1.02)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT_DIR / f"fig_paper_small_z_bsf_q2tc.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"\nSaved {OUT_DIR / 'fig_paper_small_z_bsf_q2tc.[png|pdf|svg]'}")
