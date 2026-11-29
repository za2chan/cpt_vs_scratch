#!/usr/bin/env python3
"""Professor-meeting comparison figures:
Our 65-Domain Manufacturing Models (Small/Large CPT & Scratch) vs. v3 (Small/Base/Large).

Common Baseline: Vanilla MOMENT-1-Small (A0 = 0.00), standardized by Small's per-task
pooled training-seed SD (SD_seed_Small, canonical Q2 Turning Chatter protocol).

Generates:
  1. meeting_cpt_scratch_vs_v3_trajectories.{png,pdf}
     - Top Hero: Best-so-far pooled z_ref trajectories (2k..128k) with horizontal reference
       lines for v3 Large (+0.64), v3 Base (+0.12), v3 Small (-0.52), Small Vanilla A0 (0.00),
       and Large Vanilla A0 (-2.51).
     - Bottom 2x4: Per-task BSF z_ref trajectories vs. Small Vanilla A0 with v3 baselines
       + concise summary box.
  2. meeting_peak_zscore_and_raw_vs_v3.{png,pdf}
     - Top Panel (A): Peak 7-task mean z_ref bar chart comparing our 4 peak arms
       (Large CPT, Large Scratch, Small CPT, Small Scratch) against v3 Large/Base/Small
       (common baseline = Vanilla Small A0 = 0.00).
     - Bottom 2x4 (Panels B-H + Summary Table): Per-task raw performance bar charts for
       all 7 downstream tasks with Vanilla Small A0 horizontal baseline and exact values.
  3. meeting_v3_vs_cpt_scratch_summary.csv
     - Tidy summary table of raw & z_ref metrics for all models.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

LARGE_ROOT = Path("/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/results")
V3_CSV = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval/results/comparison_vs_vanilla.csv")
SMALL_CSV = Path("/mnt/workspace/jaechan_lee/project/turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task/summary_7mfg_2k_to_128k_q2tc.csv")
FIG_DIR = LARGE_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# (large_key, small_csv_key, title, metric_label, fmt, sign, large_src, large_mkey)
TASKS = [
    ("tep",               "tep",                "TEP",               "Macro-F1 ↑",    "{:.4f}", +1, "eval_tuned", "macro_f1"),
    ("sk_chemical",       "sk_chemical",        "SK Chemical",       "Macro-F1 ↑",    "{:.3f}", +1, "eval_tuned", "macro_f1"),
    ("hydraulic_system",  "hydraulic_system",   "Hydraulic System",  "Macro-F1 ↑",    "{:.4f}", +1, "eval_tuned", "macro_f1"),
    ("turning_chatter",   "turning_chatter_fw", "Turning Chatter",   "chunk_fw F1 ↑", "{:.3f}", +1, "tc",         "chunk_fw"),
    ("samyang",           "samyang",            "Samyang",           "MSE ↓",         "{:.3f}", -1, "eval_tuned", "mse"),
    ("coal_fired_boiler", "coal_fired_boiler",  "Coal-Fired Boiler", "MSE ↓",         "{:.3f}", -1, "eval_tuned", "mse"),
    ("mcmaster",          "mcmaster_soc",       "McMaster Battery",  "MAE %p ↓",      "{:.2f}", -1, "mcmaster",   "cell_macro_mae"),
]

ALL_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
B_LABELS = ["2k", "4k", "8k", "16k", "32k", "64k", "128k"]
X_ALL = np.arange(len(ALL_BUDGETS))

LARGE_CPT_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000]
LARGE_SCR_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
SMALL_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
X_LC = X_ALL[:len(LARGE_CPT_BUDGETS)]
X_LS = X_ALL[:len(LARGE_SCR_BUDGETS)]
X_S = X_ALL[:len(SMALL_BUDGETS)]

# Unified paper palette:
#   CPT (warm start) = Orange/Amber | Scratch (cold start) = Blue | v3 = Purple family | Vanilla = Slate
C_L_CPT = "#D55E00"
C_L_SCR = "#0072B2"
C_S_CPT = "#E69F00"
C_S_SCR = "#56B4E9"
C_S_CPT_TXT = "#B45309"
C_S_SCR_TXT = "#0284C7"

C_V3_L = "#5B21B6"   # deep violet for v3 Large
C_V3_B = "#8B5CF6"   # medium violet for v3 Base
C_V3_S = "#C4B5FD"   # light lavender for v3 Small
C_V3_S_LINE = "#A78BFA"
C_V3_S_TXT = "#6D28D9"

C_VAN_S = "#334155"
C_VAN_L = "#64748B"


def z_ref(val, ref, sd, sgn):
    return sgn * (val - ref) / sd


def spread_labels(y_vals, min_gap):
    order = np.argsort(y_vals)
    pos = np.array(y_vals, dtype=float)
    for _ in range(20):
        for k in range(len(order) - 1):
            i, j = order[k], order[k + 1]
            diff = pos[j] - pos[i]
            if diff < min_gap:
                shift = 0.5 * (min_gap - diff)
                pos[i] -= shift
                pos[j] += shift
    return pos


def load_all_data():
    sdf = pd.read_csv(SMALL_CSV)
    vdf = pd.read_csv(V3_CSV)

    sd_seed = {}
    van_s = {}
    s_cpt_raw = {n: [] for n in SMALL_BUDGETS}
    s_scr_raw = {n: [] for n in SMALL_BUDGETS}
    s_cpt_z = {n: [] for n in SMALL_BUDGETS}
    s_scr_z = {n: [] for n in SMALL_BUDGETS}

    for lkey, skey, _, _, _, sgn, _, _ in TASKS:
        sub = sdf[sdf["task"] == skey].set_index("N")
        vars_14 = np.concatenate([sub["A1_sd"].values ** 2, sub["A2_sd"].values ** 2])
        sd = float(np.sqrt(np.mean(vars_14)))
        sd_seed[lkey] = sd

        r0 = sub.loc[SMALL_BUDGETS[0]]
        a0 = float(r0["A1_mean"] - sgn * r0["A1_vs_A0"])
        van_s[lkey] = a0

        for n in SMALL_BUDGETS:
            row = sub.loc[n]
            v1, v2 = float(row["A1_mean"]), float(row["A2_mean"])
            s_cpt_raw[n].append(v1)
            s_scr_raw[n].append(v2)
            s_cpt_z[n].append(z_ref(v1, a0, sd, sgn))
            s_scr_z[n].append(z_ref(v2, a0, sd, sgn))

    def load_large_arm(prefix, budgets):
        raw_d, z_d = {}, {}
        for n in budgets:
            lab = f"{prefix}_N{n}"
            rcol, zcol = [], []
            for lkey, _, _, _, _, sgn, src, mkey in TASKS:
                if src == "eval_tuned":
                    vals = []
                    for s in (42, 43, 44, 45, 46):
                        d = json.loads((LARGE_ROOT / "eval_tuned" / lab / f"seed_{s}" / lkey / "results.json").read_text())
                        v = d.get(mkey)
                        if v is None and isinstance(d.get("test"), dict):
                            v = d["test"].get(mkey)
                        vals.append(float(v))
                    val = float(np.mean(vals))
                elif src == "tc":
                    d = json.loads((LARGE_ROOT / "turning_chatter" / "oof" / f"emb__{lab}.json").read_text())
                    val = float(np.mean(d["chunk_fw_reps"]))
                elif src == "mcmaster":
                    val = float(pd.read_csv(LARGE_ROOT / "mcmaster" / lab / "summary.csv").iloc[0]["cell_macro_mae"])
                rcol.append(val)
                zcol.append(z_ref(val, van_s[lkey], sd_seed[lkey], sgn))
            raw_d[n] = rcol
            z_d[n] = zcol
        idx = [t[0] for t in TASKS]
        return pd.DataFrame(raw_d, index=idx), pd.DataFrame(z_d, index=idx)

    idx = [t[0] for t in TASKS]
    l_cpt_raw, l_cpt_z = load_large_arm("large_cpt_lr3e-4_s0", LARGE_CPT_BUDGETS)
    l_scr_raw, l_scr_z = load_large_arm("large_scratch_lr3e-4_s0", LARGE_SCR_BUDGETS)
    s_cpt_raw_df = pd.DataFrame(s_cpt_raw, index=idx)
    s_scr_raw_df = pd.DataFrame(s_scr_raw, index=idx)
    s_cpt_z_df = pd.DataFrame(s_cpt_z, index=idx)
    s_scr_z_df = pd.DataFrame(s_scr_z, index=idx)

    # v3 and Vanilla references (all normalized to Vanilla Small A0)
    refs_raw = {}
    refs_z = {}
    for sz in ("small", "base", "large"):
        sub = vdf[vdf["size"] == sz].set_index("task")
        v3_r = pd.Series({t[0]: float(sub.loc[t[0], "v3_mean"]) for t in TASKS})
        v3_z = pd.Series({t[0]: z_ref(v3_r[t[0]], van_s[t[0]], sd_seed[t[0]], t[5]) for t in TASKS})
        refs_raw[f"v3_{sz}"] = v3_r
        refs_z[f"v3_{sz}"] = v3_z

        van_r = pd.Series({t[0]: float(sub.loc[t[0], "vanilla_mean"]) for t in TASKS})
        van_z = pd.Series({t[0]: z_ref(van_r[t[0]], van_s[t[0]], sd_seed[t[0]], t[5]) for t in TASKS})
        refs_raw[f"van_{sz}"] = van_r
        refs_z[f"van_{sz}"] = van_z

    return {
        "sd_seed": sd_seed,
        "van_s": pd.Series(van_s),
        "l_cpt_raw": l_cpt_raw, "l_cpt_z": l_cpt_z,
        "l_scr_raw": l_scr_raw, "l_scr_z": l_scr_z,
        "s_cpt_raw": s_cpt_raw_df, "s_cpt_z": s_cpt_z_df,
        "s_scr_raw": s_scr_raw_df, "s_scr_z": s_scr_z_df,
        "refs_raw": refs_raw, "refs_z": refs_z,
    }


def plot_trajectories_with_v3(D):
    """Figure 1: CPT/Scratch budget trajectories + v3 Large/Base/Small baselines."""
    l_cpt_m, l_scr_m = D["l_cpt_z"].mean(axis=0), D["l_scr_z"].mean(axis=0)
    s_cpt_m, s_scr_m = D["s_cpt_z"].mean(axis=0), D["s_scr_z"].mean(axis=0)
    l_cpt_b, l_scr_b = l_cpt_m.cummax(), l_scr_m.cummax()
    s_cpt_b, s_scr_b = s_cpt_m.cummax(), s_scr_m.cummax()

    v3_l_mean = float(D["refs_z"]["v3_large"].mean())
    v3_b_mean = float(D["refs_z"]["v3_base"].mean())
    v3_s_mean = float(D["refs_z"]["v3_small"].mean())
    van_l_mean = float(D["refs_z"]["van_large"].mean())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.6,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.1,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(17.2, 11.0))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.65, 1.0, 1.0], hspace=0.45, wspace=0.28)
    pill = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.90)

    # --- Top Hero Panel ---
    ax0 = fig.add_subplot(gs[0, :])

    # Reference baselines (stop cleanly at x=6.35 so right-hand label column stays spotless)
    ax0.hlines(0.0,        -0.42, 6.35, color=C_VAN_S,     ls="--", lw=1.4, zorder=1)
    ax0.hlines(van_l_mean, -0.42, 6.35, color=C_VAN_L,     ls=":",  lw=1.25, zorder=1)
    ax0.hlines(v3_l_mean,  -0.42, 6.35, color=C_V3_L,      ls="-.", lw=2.2, zorder=3)
    ax0.hlines(v3_b_mean,  -0.42, 6.35, color=C_V3_B,      ls=(0, (5, 2, 1, 2)), lw=1.6, zorder=2)
    ax0.hlines(v3_s_mean,  -0.42, 6.35, color=C_V3_S_LINE, ls=":",  lw=1.7, zorder=2)

    # Shading for Large CPT 128k running
    ax0.axvspan(5.5, 6.35, color="#F8FAFC", alpha=0.9, zorder=0)
    ax0.axvline(5.5, color="#CBD5E1", ls="--", lw=1.0, zorder=1)
    ax0.text(5.92, 3.65, "Large CPT 128k\n(running)", ha="center", va="top",
             fontsize=8.3, color="#64748B", style="italic")

    # Faint raw trajectories
    ax0.plot(X_LC, l_cpt_m.values, color=C_L_CPT, ls=":", lw=1.3, alpha=0.42, zorder=2)
    ax0.plot(X_LS, l_scr_m.values, color=C_L_SCR, ls=":", lw=1.3, alpha=0.42, zorder=2)
    ax0.plot(X_S, s_cpt_m.values, color=C_S_CPT, ls=":", lw=1.2, alpha=0.42, zorder=2)
    ax0.plot(X_S, s_scr_m.values, color=C_S_SCR, ls=":", lw=1.2, alpha=0.42, zorder=2)

    # Bold Best-so-far curves
    ax0.plot(X_LC, l_cpt_b.values, color=C_L_CPT, ls="-",  lw=3.0, marker="o", ms=8.0, zorder=6)
    ax0.plot(X_LS, l_scr_b.values, color=C_L_SCR, ls="-",  lw=3.0, marker="s", ms=8.0, zorder=6)
    ax0.plot(X_S, s_cpt_b.values, color=C_S_CPT, ls="--", lw=2.5, marker="^", ms=7.4, zorder=5)
    ax0.plot(X_S, s_scr_b.values, color=C_S_SCR, ls="--", lw=2.5, marker="D", ms=6.6, zorder=5)

    # Value callouts along Large CPT & Large Scratch
    for i in range(len(LARGE_CPT_BUDGETS)):
        if i < 5:
            ax0.text(X_LC[i], l_cpt_b.values[i] + 0.22, f"{l_cpt_b.values[i]:+.2f}",
                     ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_L_CPT)
    ax0.text(5.0, l_cpt_b.values[-1] + 0.25, f"Large CPT: {l_cpt_b.values[-1]:+.2f}",
             ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_L_CPT, bbox=pill)

    ax0.text(X_LS[0], l_scr_b.values[0] - 0.26, f"{l_scr_b.values[0]:+.2f}",
             ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_L_SCR)
    ax0.text(X_LS[3] + 0.14, l_scr_b.values[3] - 0.30, f"{l_scr_b.values[3]:+.2f}",
             ha="left", va="top", fontsize=8.8, fontweight="bold", color=C_L_SCR, bbox=pill)

    # Left-side label for Large Vanilla A0
    ax0.text(-0.34, van_l_mean - 0.18, f"Large Vanilla A0 ({van_l_mean:+.2f})",
             ha="left", va="top", fontsize=8.7, color=C_VAN_L, fontweight="bold")

    # Right-side clean non-overlapping callouts for endpoints + v3 baselines + Small Vanilla A0
    right_items = [
        (float(l_scr_b.values[-1]), f"Large Scr: {l_scr_b.values[-1]:+.2f}",     C_L_SCR,      6.0),
        (float(s_cpt_b.values[-1]), f"Small CPT (3s): {s_cpt_b.values[-1]:+.2f}", C_S_CPT_TXT, 6.0),
        (float(s_scr_b.values[-1]), f"Small Scr (3s): {s_scr_b.values[-1]:+.2f}", C_S_SCR_TXT, 6.0),
        (v3_l_mean,                 f"v3 Large: {v3_l_mean:+.2f}",              C_V3_L,       6.35),
        (v3_b_mean,                 f"v3 Base: {v3_b_mean:+.2f}",               C_V3_B,       6.35),
        (0.0,                       "Small Vanilla A0: 0.00",                   C_VAN_S,      6.35),
        (v3_s_mean,                 f"v3 Small: {v3_s_mean:+.2f}",              C_V3_S_TXT,   6.35),
    ]
    adj_ry = spread_labels([it[0] for it in right_items], min_gap=0.47)
    for y_pos, (orig_y, txt, col, x_src) in zip(adj_ry, right_items):
        ax0.plot([x_src + 0.05, 6.46], [orig_y, y_pos], color=col, lw=0.8, alpha=0.55)
        ax0.text(6.50, y_pos, txt, ha="left", va="center", fontsize=8.8,
                 fontweight="bold", color=col, bbox=pill)

    ax0.set_xticks(X_ALL)
    ax0.set_xticklabels(B_LABELS, fontweight="bold", fontsize=11)
    ax0.set_xlim(-0.42, 8.15)
    ax0.set_ylim(-4.75, 3.85)
    ax0.set_ylabel("7-Task Mean Pooled z_ref\nvs. Vanilla Small A0 (SD_seed ↑)")
    ax0.set_title(
        "CPT & Scratch Budget Scaling vs. v3 Baselines (Common Baseline: Vanilla MOMENT-Small A0 = 0.00, 7 Pure Mfg Tasks)",
        fontsize=12.8, pad=10,
    )
    ax0.grid(axis="y", ls="--", alpha=0.32)

    handles = [
        Line2D([0], [0], color=C_L_CPT,     lw=3.0, ls="-",  marker="o", ms=7.0, label="Large CPT (lr=3e-4, s0, 2k–64k) — BSF"),
        Line2D([0], [0], color=C_L_SCR,     lw=3.0, ls="-",  marker="s", ms=7.0, label="Large Scratch (lr=3e-4, s0, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_S_CPT,     lw=2.4, ls="--", marker="^", ms=6.4, label="Small CPT (A1, 3-seed, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_S_SCR,     lw=2.4, ls="--", marker="D", ms=5.8, label="Small Scratch (A2, 3-seed, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_V3_L,      lw=2.2, ls="-.",                     label=f"v3 Large ref ({v3_l_mean:+.2f})"),
        Line2D([0], [0], color=C_V3_B,      lw=1.6, ls=(0, (5, 2, 1, 2)),        label=f"v3 Base ref ({v3_b_mean:+.2f})"),
        Line2D([0], [0], color=C_V3_S_LINE, lw=1.7, ls=":",                      label=f"v3 Small ref ({v3_s_mean:+.2f})"),
        Line2D([0], [0], color=C_VAN_S,     lw=1.4, ls="--",                     label="Vanilla Small A0 (0.00) | Dotted = Raw"),
    ]
    ax0.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.995, 0.02),
               ncol=2, frameon=True, facecolor="white", framealpha=0.96,
               edgecolor="#CBD5E1", fontsize=8.3)

    # --- Bottom 7 Per-Task Panels ---
    positions = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2)]
    for (r, c), (lkey, _, title, mlabel, _, _, _, _) in zip(positions, TASKS):
        ax = fig.add_subplot(gs[r, c])
        lc = np.maximum.accumulate(D["l_cpt_z"].loc[lkey].values)
        ls = np.maximum.accumulate(D["l_scr_z"].loc[lkey].values)
        sc = np.maximum.accumulate(D["s_cpt_z"].loc[lkey].values)
        ss = np.maximum.accumulate(D["s_scr_z"].loc[lkey].values)
        v3l = float(D["refs_z"]["v3_large"][lkey])
        v3b = float(D["refs_z"]["v3_base"][lkey])
        v3s = float(D["refs_z"]["v3_small"][lkey])

        ax.axhline(0.0, color=C_VAN_S, ls="--", lw=1.0, zorder=1)
        ax.axhline(v3l, color=C_V3_L, ls="-.", lw=1.6, zorder=2)
        ax.axhline(v3b, color=C_V3_B, ls=(0, (4, 2, 1, 2)), lw=1.1, alpha=0.85, zorder=2)
        ax.axhline(v3s, color=C_V3_S_LINE, ls=":", lw=1.2, alpha=0.85, zorder=2)
        ax.axvline(5.5, color="#E2E8F0", ls="--", lw=0.85, zorder=1)

        ax.plot(X_LC, lc, color=C_L_CPT, ls="-",  lw=2.2, marker="o", ms=4.4, zorder=6)
        ax.plot(X_LS, ls, color=C_L_SCR, ls="-",  lw=2.2, marker="s", ms=4.4, zorder=6)
        ax.plot(X_S, sc, color=C_S_CPT, ls="--", lw=1.9, marker="^", ms=4.2, zorder=5)
        ax.plot(X_S, ss, color=C_S_SCR, ls="--", lw=1.9, marker="D", ms=3.8, zorder=5)

        ax.set_title(f"{title} ({mlabel})", fontsize=10.2)
        ax.set_xticks(X_ALL)
        ax.set_xticklabels(B_LABELS, fontsize=8.0)
        ax.grid(axis="y", ls="--", alpha=0.28)
        if c == 0:
            ax.set_ylabel("z_ref vs. Small A0")

        ymin, ymax = ax.get_ylim()
        yspan = max(ymax - ymin, 1e-6)
        end_items = [
            (lc[-1], C_L_CPT, f"{lc[-1]:+.1f}"),
            (ls[-1], C_L_SCR, f"{ls[-1]:+.1f}"),
            (v3l,    C_V3_L,  f"v3L {v3l:+.1f}"),
        ]
        adj_y = spread_labels([e[0] for e in end_items], 0.16 * yspan)
        ax.set_ylim(min(ymin, min(adj_y) - 0.08 * yspan), max(ymax, max(adj_y) + 0.08 * yspan))
        for y_pos, (_, col, lbl) in zip(adj_y, end_items):
            ax.text(6.16, y_pos, lbl, va="center", ha="left", fontsize=7.6,
                    fontweight="bold", color=col, bbox=pill)
        ax.set_xlim(-0.32, 7.95)

    # --- 8th Cell: Meeting Key Takeaways Box ---
    ax_note = fig.add_subplot(gs[2, 3])
    ax_note.axis("off")
    note_txt = (
        "Summary vs. Vanilla Small A0 (0.00)\n"
        "───────────────────────────────────\n"
        "Our 65-Dom Peak BSF (z_ref):\n"
        f"  Large CPT (64k)    : {l_cpt_b.max():+6.2f} (#1)\n"
        f"  Large Scratch (64k): {l_scr_b.max():+6.2f} (#2)\n"
        f"  Small CPT (32k)    : {s_cpt_b.max():+6.2f} (#3)\n"
        f"  Small Scratch(128k): {s_scr_b.max():+6.2f} (#4)\n\n"
        "v3 Retrain Baselines (z_ref):\n"
        f"  v3 Large           : {v3_l_mean:+6.2f}\n"
        f"  v3 Base            : {v3_b_mean:+6.2f}\n"
        f"  v3 Small           : {v3_s_mean:+6.2f}\n\n"
        "Key Takeaway:\n"
        f"• Large CPT beats v3 Large by\n"
        f"  {l_cpt_b.max() - v3_l_mean:+.2f} SD (even at 2k: {l_cpt_b[2000]:+.2f}).\n"
        "• Even Small CPT/Scr beat v3 Large."
    )
    ax_note.text(
        0.02, 0.97, note_txt, va="top", ha="left", fontsize=8.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1),
    )

    out_png = FIG_DIR / "meeting_cpt_scratch_vs_v3_trajectories.png"
    out_pdf = FIG_DIR / "meeting_cpt_scratch_vs_v3_trajectories.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


def plot_peak_bar_and_raw(D):
    """Figure 2: Peak z-score bar chart + 7 per-task raw performance bar charts."""
    # Identify peak budget (global max 7-task mean z_ref) for each of our 4 arms
    best_lc_n = int(D["l_cpt_z"].mean(axis=0).idxmax())
    best_ls_n = int(D["l_scr_z"].mean(axis=0).idxmax())
    best_sc_n = int(D["s_cpt_z"].mean(axis=0).idxmax())
    best_ss_n = int(D["s_scr_z"].mean(axis=0).idxmax())

    bar_models = [
        ("Large CPT",     f"Large CPT\n(64k)",     C_L_CPT, D["l_cpt_raw"][best_lc_n], D["l_cpt_z"][best_lc_n], "#7C2D12"),
        ("Large Scratch", f"Large Scr\n(64k)",     C_L_SCR, D["l_scr_raw"][best_ls_n], D["l_scr_z"][best_ls_n], "#0C4A6E"),
        ("Small CPT",     f"Small CPT\n(32k, 3s)", C_S_CPT, D["s_cpt_raw"][best_sc_n], D["s_cpt_z"][best_sc_n], "#92400E"),
        ("Small Scratch", f"Small Scr\n(128k,3s)", C_S_SCR, D["s_scr_raw"][best_ss_n], D["s_scr_z"][best_ss_n], "#0369A1"),
        ("v3 Large",      "v3\nLarge",             C_V3_L,  D["refs_raw"]["v3_large"], D["refs_z"]["v3_large"], "#3B0764"),
        ("v3 Base",       "v3\nBase",              C_V3_B,  D["refs_raw"]["v3_base"],  D["refs_z"]["v3_base"],  "#5B21B6"),
        ("v3 Small",      "v3\nSmall",             C_V3_S,  D["refs_raw"]["v3_small"], D["refs_z"]["v3_small"], "#6D28D9"),
    ]
    short_xlabels = ["L-CPT", "L-Scr", "S-CPT", "S-Scr", "v3-L", "v3-B", "v3-S"]

    # Export tidy summary CSV
    csv_rows = []
    for name, _, _, raw_s, z_s, _ in bar_models:
        row = {"model": name, "mean_z_ref": float(z_s.mean())}
        for lkey, *_ in TASKS:
            row[f"{lkey}_raw"] = float(raw_s[lkey])
            row[f"{lkey}_z_ref"] = float(z_s[lkey])
        csv_rows.append(row)
    # Also add Vanilla Small & Vanilla Large rows to CSV
    for label, raw_s, z_s in [
        ("Vanilla Small (A0)", D["van_s"], pd.Series({t[0]: 0.0 for t in TASKS})),
        ("Vanilla Large (A0)", D["refs_raw"]["van_large"], D["refs_z"]["van_large"]),
    ]:
        row = {"model": label, "mean_z_ref": float(z_s.mean())}
        for lkey, *_ in TASKS:
            row[f"{lkey}_raw"] = float(raw_s[lkey])
            row[f"{lkey}_z_ref"] = float(z_s[lkey])
        csv_rows.append(row)
    out_csv = FIG_DIR / "meeting_v3_vs_cpt_scratch_summary.csv"
    pd.DataFrame(csv_rows).round(5).to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.1,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(17.2, 11.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.35, 1.0, 1.0], hspace=0.48, wspace=0.30)

    # ------------------------------------------------------------------
    # Top Panel (A): Peak 7-Task Mean z_ref Bar Chart (spanning 4 cols)
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, :])
    x_bars = np.array([0.0, 1.0, 2.0, 3.0, 4.45, 5.45, 6.45])
    mean_zs = [float(m[4].mean()) for m in bar_models]
    colors = [m[2] for m in bar_models]
    edge_cols = [m[5] for m in bar_models]

    # Subtle group background shading
    axA.axvspan(-0.55, 3.55, color="#FFFBF5", alpha=0.75, zorder=0)
    axA.axvspan(3.90, 7.00, color="#F5F3FF", alpha=0.65, zorder=0)
    axA.axvline(3.725, color="#CBD5E1", ls="--", lw=1.2, zorder=1)

    axA.axhline(0.0, color=C_VAN_S, ls="--", lw=1.5, zorder=2)
    axA.text(6.95, 0.08, "Vanilla Small A0 = 0.00", ha="right", va="bottom",
             fontsize=9.0, fontweight="bold", color=C_VAN_S)

    bars = axA.bar(x_bars, mean_zs, width=0.66, color=colors, edgecolor=edge_cols, linewidth=1.2, zorder=4)

    for xb, mz, ec in zip(x_bars, mean_zs, edge_cols):
        if mz >= 0:
            axA.text(xb, mz + 0.09, f"{mz:+.2f}", ha="center", va="bottom",
                     fontsize=10.8, fontweight="bold", color=ec)
        else:
            axA.text(xb, mz - 0.10, f"{mz:+.2f}", ha="center", va="top",
                     fontsize=10.8, fontweight="bold", color=ec)

    # Group headers
    axA.text(1.5, 3.78, "Our 65-Domain Manufacturing Models (Peak Best-so-far Checkpoint)",
             ha="center", va="top", fontsize=10.4, fontweight="bold", color="#1E293B",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", lw=0.9))
    axA.text(5.45, 3.78, "v3 Retrain Models",
             ha="center", va="top", fontsize=10.4, fontweight="bold", color=C_V3_L,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#C4B5FD", lw=0.9))

    # Delta callout arrow: Large CPT vs v3 Large
    v3l_z = mean_zs[4]
    lc_z = mean_zs[0]
    axA.annotate(
        f"Large CPT vs. v3 Large: {lc_z - v3l_z:+.2f} SD",
        xy=(4.45, v3l_z + 0.56), xytext=(2.85, 3.05),
        ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_L_CPT,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7ED", edgecolor=C_L_CPT, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_L_CPT, lw=1.4, connectionstyle="arc3,rad=-0.12"),
    )

    axA.set_xticks(x_bars)
    axA.set_xticklabels([m[1] for m in bar_models], fontweight="bold", fontsize=9.8)
    axA.set_xlim(-0.62, 7.08)
    axA.set_ylim(-1.15, 4.02)
    axA.set_ylabel("7-Task Mean Pooled z_ref\nvs. Vanilla Small A0 (SD_seed ↑)")
    axA.set_title("(A) Peak 7-Task Mean z-Score: Our 4 CPT/Scratch Arms vs. v3 (Small / Base / Large) — Baseline: Vanilla Small A0 = 0.00",
                  fontsize=12.4, pad=10)
    axA.grid(axis="y", ls="--", alpha=0.32, zorder=0)

    # ------------------------------------------------------------------
    # Bottom 7 Panels (B-H): Per-Task Raw Performance Bar Charts
    # ------------------------------------------------------------------
    positions = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2)]
    x_sub = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35, 6.35])

    for idx, ((r, c), (lkey, _, title, mlabel, fmt, sgn, _, _)) in enumerate(zip(positions, TASKS)):
        ax = fig.add_subplot(gs[r, c])
        vals = [float(m[3][lkey]) for m in bar_models]
        a0_val = float(D["van_s"][lkey])

        # Determine y-axis range cleanly zoomed around data + A0
        all_v = vals + [a0_val]
        vmin, vmax = min(all_v), max(all_v)
        span = max(vmax - vmin, 1e-6)
        y_lo = vmin - 0.24 * span
        y_hi = vmax + 0.44 * span
        if lkey in ("tep", "hydraulic_system"):
            y_hi = min(1.0018, vmax + 0.40 * span)

        ax.axvline(3.675, color="#CBD5E1", ls=":", lw=1.0, zorder=1)
        ax.axhline(a0_val, color=C_VAN_S, ls="--", lw=1.35, zorder=3)

        # Draw bars anchored from y_lo so differences on tight-range metrics (TEP/Hydraulic) are crystal clear
        heights = [v - y_lo for v in vals]
        ax.bar(x_sub, heights, bottom=y_lo, width=0.68, color=colors, edgecolor=edge_cols, linewidth=1.0, zorder=4)

        # Find best model for star marker
        best_idx = int(np.argmax(vals) if sgn > 0 else np.argmin(vals))

        bar_pill = dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.82)
        for j, (xb, v, ec) in enumerate(zip(x_sub, vals, edge_cols)):
            lbl = fmt.format(v)
            if j == best_idx:
                lbl = "★" + lbl
            ax.text(xb, v + 0.03 * (y_hi - y_lo), lbl, ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold" if j == best_idx else "normal",
                    color=ec, rotation=22, bbox=bar_pill, zorder=6)

        # Baseline label (top-left or bottom-right inside axis where unobstructed)
        ax.text(0.98, 0.96, f"Small A0 = {fmt.format(a0_val)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_VAN_S,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", alpha=0.92, lw=0.8))

        letter = chr(ord("B") + idx)
        ax.set_title(f"({letter}) {title} ({mlabel})", fontsize=10.3, pad=6)
        ax.set_xticks(x_sub)
        ax.set_xticklabels(short_xlabels, fontsize=7.8, fontweight="bold", rotation=28, ha="right")
        ax.set_xlim(-0.60, 6.95)
        ax.set_ylim(y_lo, y_hi)
        ax.grid(axis="y", ls="--", alpha=0.28, zorder=0)
        if c == 0:
            ax.set_ylabel("Raw Metric")

    # ------------------------------------------------------------------
    # 8th Cell: Compact Comparison Summary Box
    # ------------------------------------------------------------------
    ax_box = fig.add_subplot(gs[2, 3])
    ax_box.axis("off")

    # Compute wins vs v3 Large for each of our 4 peak models
    v3l_raw = D["refs_raw"]["v3_large"]
    wins_vs_v3l = {}
    for name, _, _, raw_s, _, _ in bar_models[:4]:
        w = sum(1 for lkey, _, _, _, _, sgn, _, _ in TASKS if sgn * (raw_s[lkey] - v3l_raw[lkey]) > 0)
        wins_vs_v3l[name] = w

    box_txt = (
        "Peak z_ref & Win-Rate vs. v3 Large\n"
        "──────────────────────────────────\n"
        f"Large CPT (64k)  : {mean_zs[0]:+5.2f}  ({wins_vs_v3l['Large CPT']}/7)\n"
        f"Large Scr (64k)  : {mean_zs[1]:+5.2f}  ({wins_vs_v3l['Large Scratch']}/7)\n"
        f"Small CPT (32k)  : {mean_zs[2]:+5.2f}  ({wins_vs_v3l['Small CPT']}/7)\n"
        f"Small Scr (128k) : {mean_zs[3]:+5.2f}  ({wins_vs_v3l['Small Scratch']}/7)\n"
        "──────────────────────────────────\n"
        f"v3 Large         : {mean_zs[4]:+5.2f}  (ref)\n"
        f"v3 Base          : {mean_zs[5]:+5.2f}\n"
        f"v3 Small         : {mean_zs[6]:+5.2f}\n"
        f"Vanilla Small A0 : +0.00  (base)\n"
        f"Vanilla Large A0 : {float(D['refs_z']['van_large'].mean()):+5.2f}\n\n"
        "• ★ = best raw score per task.\n"
        "• ↑ higher better, ↓ lower better.\n"
        "• All z_ref scaled by SD_seed_Small."
    )
    ax_box.text(
        0.02, 0.97, box_txt, va="top", ha="left", fontsize=8.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1),
    )

    fig.suptitle(
        "Professor Meeting Summary: Peak z-Score & Per-Task Raw Performance — CPT/Scratch vs. v3 (Small / Base / Large)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )

    out_png = FIG_DIR / "meeting_peak_zscore_and_raw_vs_v3.png"
    out_pdf = FIG_DIR / "meeting_peak_zscore_and_raw_vs_v3.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


def main():
    D = load_all_data()
    plot_trajectories_with_v3(D)
    plot_peak_bar_and_raw(D)


if __name__ == "__main__":
    main()
