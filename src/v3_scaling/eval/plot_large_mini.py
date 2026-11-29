#!/usr/bin/env python3
"""Generate clean, poster-ready mini horizontal bar chart (point estimates):
MOMENT-1-Large Manufacturing CPT (v3_large) vs Public MOMENT-1-Large across 7 downstream tasks.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

EVAL_ROOT = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval")
RES_ROOT = EVAL_ROOT / "results"
OUT_DIR = RES_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RES_ROOT / "comparison_vs_vanilla.csv")
sub = df[df["size"] == "large"].copy()

LABELS = {
    "samyang": "Samyang (FC, MSE)",
    "coal_fired_boiler": "Coal-Fired Boiler (FC, MSE)",
    "mcmaster": "McMaster Battery (Reg, MAE)",
    "sk_chemical": "SK Chemical (Cls, F1)",
    "turning_chatter": "Turning Chatter (Cls, F1)",
    "hydraulic_system": "Hydraulic System (Cls, F1)",
    "tep": "TEP (Cls, F1)",
}

sub["label"] = sub["task"].map(LABELS)
sub = sub.sort_values("rel_gain_pct", ascending=True).reset_index(drop=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})

fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=300)

y = np.arange(len(sub))
colors = []
edge_colors = []
for r in sub.itertuples():
    if r.rel_gain_pct > 0.05:
        colors.append("#2563EB")       # Unified CPT royal blue
        edge_colors.append("#1D4ED8")
    else:
        colors.append("#CBD5E1")       # Neutral gray (saturated tie)
        edge_colors.append("#64748B")

ax.barh(y, sub["rel_gain_pct"], height=0.58, color=colors, edgecolor=edge_colors, linewidth=0.9, zorder=3)

# Public MOMENT-Large baseline at 0%
ax.axvline(0.0, color="#0F766E", linestyle="--", linewidth=1.4, zorder=2)

# Clean value labels directly next to each bar
for i, r in enumerate(sub.itertuples()):
    x_pos = max(r.rel_gain_pct, 0.0) + 0.25
    if r.task == "tep":
        txt = "0.0% (saturated: 0.998)"
        ax.text(x_pos, i, txt, va="center", ha="left", fontsize=8.6, color="#475569")
    elif r.task == "mcmaster":
        txt = f"+{r.rel_gain_pct:.1f}% (3/3 cells)"
        ax.text(x_pos, i, txt, va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1D4ED8")
    else:
        txt = f"+{r.rel_gain_pct:.1f}%"
        ax.text(x_pos, i, txt, va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1D4ED8")

ax.set_yticks(y)
ax.set_yticklabels(sub["label"], fontsize=9.2, color="#0F172A")
ax.set_xlabel("Relative Gain over Public MOMENT-Large (%, ↑ = Better)", fontsize=9.3, fontweight="bold", color="#0F172A", labelpad=5)
ax.set_xlim(-0.6, 15.2)
ax.grid(axis="x", linestyle=":", linewidth=0.7, color="#CBD5E1", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.set_title(
    "MOMENT-Large: Manufacturing CPT vs. Public MOMENT (6/7 Improved, 1 Saturated)",
    fontsize=10.3, fontweight="bold", color="#0F172A", pad=20, loc="left"
)

legend_handles = [
    Patch(facecolor="#2563EB", edgecolor="#1D4ED8", label="Manufacturing CPT (Large) gain"),
    Line2D([0], [0], color="#0F766E", linestyle="--", linewidth=1.4, label="Public MOMENT-Large (0%)"),
]
ax.legend(
    handles=legend_handles, loc="upper left", bbox_to_anchor=(-0.01, 1.12),
    ncol=2, frameon=False, fontsize=8.0, handlelength=1.6, columnspacing=1.2, handletextpad=0.5
)

fig.text(
    0.015, 0.01,
    "Mean over 5 head seeds (Table 7 tasks), 10 CV repeats (Turning Chatter), and 3 LOCO cells (McMaster).",
    fontsize=7.3, color="#475569"
)

plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.96])

pdf_path = OUT_DIR / "large_rel_gain_mini.pdf"
png_path = OUT_DIR / "large_rel_gain_mini.png"
fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=300, bbox_inches="tight")
print(f"Saved:\n  {pdf_path}\n  {png_path}")
