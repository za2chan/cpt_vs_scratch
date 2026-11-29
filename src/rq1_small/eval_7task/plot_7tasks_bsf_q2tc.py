#!/usr/bin/env python3
"""
Per-Task Best-so-Far (n <= B) Performance across all 7 Pure Manufacturing Tasks
(MOMENT-1-Small, 65-domain, 3 Seeds, with unified Q2-protocol Turning Chatter).

Layout: 2 x 4 grid
  - Panels (A)-(G): 7 individual tasks (actual metrics; MSE/MAE panels inverted so Higher = Better everywhere)
      - Solid lines: Best-so-Far (n <= B, 3-seed mean)
      - Faded dotted lines: Raw exact-step (at step B)
      - Dashed horizontal line: Vanilla MOMENT-Small (A0)
      - Shaded fill between BSF curves (orange = CPT leads, blue = Scratch leads)
  - Panel (H): 7-Task Pooled Mean z-Score Best-so-Far summary + shared legend
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path("/mnt/workspace/jaechan_lee/project/turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task")
CSV_PATH = BASE / "summary_7mfg_2k_to_128k_q2tc.csv"
BSF_JSON = BASE / "best_so_far_results_q2tc.json"

df = pd.read_csv(CSV_PATH)
bsf_data = json.loads(BSF_JSON.read_text())

BUDGETS = bsf_data["budgets"]
BUDGET_LABELS = ["2k", "4k", "8k", "16k", "32k", "64k", "128k"]
X_POS = np.arange(len(BUDGETS))
SEED_SD = bsf_data["seed_sd"]

TASK_SPECS = [
    ("tep",                "TEP",                "Macro-F1 (↑)",         True,  "{:.4f}"),
    ("sk_chemical",        "SK Chemical",        "Macro-F1 (↑)",         True,  "{:.3f}"),
    ("hydraulic_system",   "Hydraulic System",   "Macro-F1 (↑)",         True,  "{:.4f}"),
    ("turning_chatter_fw", "Turning Chatter (Q2)", "chunk_fw F1 (↑)",    True,  "{:.3f}"),
    ("samyang",            "Samyang",            "MSE (↑ Better, Inv.)", False, "{:.3f}"),
    ("coal_fired_boiler",  "Coal-Fired Boiler",  "MSE (↑ Better, Inv.)", False, "{:.3f}"),
    ("mcmaster_soc",       "McMaster Battery",   "MAE %p (↑ Better, Inv.)", False, "{:.2f}"),
]

C_CPT = "#D55E00"  # Warm start (CPT) -> Orange
C_SCR = "#0072B2"  # Cold start (Scratch) -> Blue
C_A0 = "#334155"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.15,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

fig, axes = plt.subplots(2, 4, figsize=(18.4, 8.8), gridspec_kw={"wspace": 0.25, "hspace": 0.30})
axes_flat = axes.flatten()

# Also store z-scores for Panel H
Z1 = np.zeros((len(TASK_SPECS), len(BUDGETS)))
Z2 = np.zeros((len(TASK_SPECS), len(BUDGETS)))

for idx, (tkey, title, ylabel, higher, fmt) in enumerate(TASK_SPECS):
    ax = axes_flat[idx]
    sub = df[df["task"] == tkey].sort_values("N")
    a1_raw = sub["A1_mean"].values
    a2_raw = sub["A2_mean"].values

    # Recover A0 from A1_mean and A1_vs_A0 (higher: A1_vs_A0 = A1 - A0; lower: A1_vs_A0 = A0 - A1)
    if higher:
        a0 = float((sub["A1_mean"] - sub["A1_vs_A0"]).iloc[0])
        a1_bsf = np.maximum.accumulate(a1_raw)
        a2_bsf = np.maximum.accumulate(a2_raw)
        cpt_better = a1_bsf >= a2_bsf
    else:
        a0 = float((sub["A1_mean"] + sub["A1_vs_A0"]).iloc[0])
        a1_bsf = np.minimum.accumulate(a1_raw)
        a2_bsf = np.minimum.accumulate(a2_raw)
        cpt_better = a1_bsf <= a2_bsf

    Z1[idx] = sub["A1_vs_A0"].values / SEED_SD[tkey]
    Z2[idx] = sub["A2_vs_A0"].values / SEED_SD[tkey]

    ax.axhline(a0, color=C_A0, linestyle="--", linewidth=1.35, zorder=1.5)
    ax.grid(True, linestyle="--", alpha=0.30, zorder=0)

    # Raw dotted
    ax.plot(X_POS, a1_raw, color=C_CPT, linestyle=":", linewidth=1.5, alpha=0.50, marker="o", markersize=3.8, zorder=2.5)
    ax.plot(X_POS, a2_raw, color=C_SCR, linestyle=":", linewidth=1.5, alpha=0.50, marker="s", markersize=3.8, zorder=2.5)

    # Best-so-Far solid
    ax.plot(X_POS, a1_bsf, color=C_CPT, linewidth=2.5, marker="o", markersize=6.6, zorder=4)
    ax.plot(X_POS, a2_bsf, color=C_SCR, linewidth=2.5, marker="s", markersize=6.2, zorder=4)

    # Shaded advantage
    ax.fill_between(X_POS, a2_bsf, a1_bsf, where=cpt_better, interpolate=True, color=C_CPT, alpha=0.11, zorder=2)
    ax.fill_between(X_POS, a2_bsf, a1_bsf, where=~cpt_better, interpolate=True, color=C_SCR, alpha=0.14, zorder=2)

    # Compute y-limits with clean padding, invert if lower=better
    all_vals = np.concatenate([a1_raw, a2_raw, [a0]])
    vmin, vmax = float(all_vals.min()), float(all_vals.max())
    span = max(vmax - vmin, 1e-6)
    if higher:
        ax.set_ylim(vmin - 0.16 * span, vmax + 0.22 * span)
        dy = 0.045 * span
    else:
        # Inverted y-axis: bottom = vmax (worse), top = vmin (better)
        ax.set_ylim(vmax + 0.18 * span, vmin - 0.24 * span)
        dy = -0.045 * span

    # Annotate start (2k) and end (128k) Best-so-Far values cleanly
    for i in (0, 6):
        v1, v2 = a1_bsf[i], a2_bsf[i]
        c_top = (v1 >= v2) if higher else (v1 <= v2)
        ha = "left" if i == 0 else "right"
        x_off = 0.05 if i == 0 else -0.05
        ax.text(X_POS[i] + x_off, v1 + (dy if c_top else -dy), fmt.format(v1),
                ha=ha, va=("bottom" if c_top else "top"), fontsize=8.3, fontweight="bold", color=C_CPT)
        ax.text(X_POS[i] + x_off, v2 + (-dy if c_top else dy), fmt.format(v2),
                ha=ha, va=("top" if c_top else "bottom"), fontsize=8.3, fontweight="bold", color=C_SCR)

    # Badge at bottom-right showing <=128k BSF winner & Vanilla beat status
    gap128 = (a1_bsf[-1] - a2_bsf[-1]) if higher else (a2_bsf[-1] - a1_bsf[-1])
    if abs(gap128) < 1e-4:
        win_txt, bcol = "≤128k: Tie", "#475569"
    elif gap128 > 0:
        win_txt, bcol = f"≤128k: CPT +{fmt.format(abs(gap128))}", C_CPT
    else:
        win_txt, bcol = f"≤128k: Scr +{fmt.format(abs(gap128))}", C_SCR

    beat_a0_c = (a1_bsf[-1] > a0) if higher else (a1_bsf[-1] < a0)
    beat_a0_s = (a2_bsf[-1] > a0) if higher else (a2_bsf[-1] < a0)
    a0_tag = f"vs A0: CPT {'✓' if beat_a0_c else '✗'} | Scr {'✓' if beat_a0_s else '✗'}"

    ax.text(0.97, 0.05, f"{win_txt}\n{a0_tag}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.9, fontweight="bold", color=bcol,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=bcol, lw=0.85, alpha=0.92))

    letter = chr(ord("A") + idx)
    ax.set_title(f"({letter}) {title}", pad=7)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xticks(X_POS)
    ax.set_xticklabels([f"≤{l}" for l in BUDGET_LABELS], fontsize=8.6, fontweight="bold")
    ax.set_xlim(-0.45, 6.45)
    if idx >= 4:
        ax.set_xlabel("Max Budget B (Steps)", fontsize=9.5)

# --- Panel H: Per-Task Best-so-Far Pooled Mean z-Score Summary ---
ax_h = axes_flat[7]
pt_z1 = np.maximum.accumulate(Z1, axis=1).mean(axis=0)
pt_z2 = np.maximum.accumulate(Z2, axis=1).mean(axis=0)
raw_z1 = Z1.mean(axis=0)
raw_z2 = Z2.mean(axis=0)

ax_h.axhline(0.0, color=C_A0, linestyle="--", linewidth=1.35, zorder=1.5)
ax_h.grid(True, linestyle="--", alpha=0.30, zorder=0)
ax_h.plot(X_POS, raw_z1, color=C_CPT, linestyle=":", linewidth=1.5, alpha=0.50, marker="o", markersize=3.8, zorder=2.5)
ax_h.plot(X_POS, raw_z2, color=C_SCR, linestyle=":", linewidth=1.5, alpha=0.50, marker="s", markersize=3.8, zorder=2.5)
ax_h.plot(X_POS, pt_z1, color=C_CPT, linewidth=2.6, marker="o", markersize=6.8, zorder=4)
ax_h.plot(X_POS, pt_z2, color=C_SCR, linewidth=2.6, marker="s", markersize=6.4, zorder=4)
ax_h.fill_between(X_POS, pt_z2, pt_z1, where=(pt_z1 >= pt_z2), interpolate=True, color=C_CPT, alpha=0.11, zorder=2)

# Significance stars from per_task_bsf in json
pt_sig = [r["sig"] for r in bsf_data["per_task_bsf"]]
for i in range(len(BUDGETS)):
    ax_h.text(X_POS[i], 2.25, "*" if pt_sig[i] else "ns", ha="center", va="center",
              fontsize=11 if pt_sig[i] else 8.2, fontweight="bold", color=C_CPT if pt_sig[i] else "#64748B")
for i in (0, 4, 6):
    ax_h.text(X_POS[i], pt_z1[i] + 0.16, f"{pt_z1[i]:+.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_CPT)
    ax_h.text(X_POS[i], pt_z2[i] - 0.18, f"{pt_z2[i]:+.2f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color=C_SCR)

ax_h.set_title("(H) Per-Task BSF Pooled Mean z", pad=7)
ax_h.set_ylabel("Mean z vs. Vanilla A0 (↑)", fontsize=9.5)
ax_h.set_xlabel("Max Budget B (Steps)", fontsize=9.5)
ax_h.set_xticks(X_POS)
ax_h.set_xticklabels([f"≤{l}" for l in BUDGET_LABELS], fontsize=8.6, fontweight="bold")
ax_h.set_xlim(-0.45, 6.45)
ax_h.set_ylim(-3.1, 2.6)

# Shared top legend
handles = [
    Line2D([0], [0], color=C_CPT, marker="o", lw=2.6, markersize=6.8, label="CPT (A1) Best-so-Far (n ≤ B, 3-seed mean)"),
    Line2D([0], [0], color=C_SCR, marker="s", lw=2.6, markersize=6.4, label="Scratch (A2) Best-so-Far (n ≤ B, 3-seed mean)"),
    Line2D([0], [0], color=C_CPT, marker="o", lw=1.5, ls=":", alpha=0.60, markersize=4.0, label="Raw CPT / Scratch (exact step B)"),
    Line2D([0], [0], color=C_A0, lw=1.35, ls="--", label="Vanilla MOMENT-Small (A0)"),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4,
           frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9.3)
fig.suptitle("MOMENT-1-Small (65-Domain, 3 Seeds): Per-Task Best-so-Far Performance (Unified Q2 Turning Chatter Protocol)",
             fontsize=13.8, fontweight="bold", y=1.01)

for ext in ("png", "pdf"):
    fig.savefig(BASE / f"fig_7tasks_bsf_q2tc.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {BASE / 'fig_7tasks_bsf_q2tc.[png|pdf]'}")
