#!/usr/bin/env python3
"""Compare Best-so-far Relative Gain (%) normalized to a SINGLE COMMON BASELINE:
Vanilla MOMENT-1-Small (A0 = 0%) across ALL 7 Pure Mfg Tasks.
Shows Small (3-seed mean, 2k..128k) vs. Large (s0, 2k..64k), plus Large Vanilla (A0) reference.
"""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LARGE_ROOT = Path("/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/results")
VAN_CSV = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval/results/comparison_vs_vanilla.csv")
SMALL_7TASK_CSV = Path("/mnt/workspace/jaechan_lee/project/turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task/summary_7mfg_2k_to_128k_q2tc.csv")
FIG_DIR = LARGE_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/1a189848-596b-438a-9c7f-5e773f31401a")

TASKS = [
    ("tep",               "tep",                "TEP",               "Macro-F1 ↑",    +1, "eval_tuned", "macro_f1"),
    ("sk_chemical",       "sk_chemical",        "SK Chemical",       "Macro-F1 ↑",    +1, "eval_tuned", "macro_f1"),
    ("hydraulic_system",  "hydraulic_system",   "Hydraulic System",  "Macro-F1 ↑",    +1, "eval_tuned", "macro_f1"),
    ("turning_chatter",   "turning_chatter_fw", "Turning Chatter",   "chunk_fw F1 ↑", +1, "tc",         "chunk_fw"),
    ("samyang",           "samyang",            "Samyang",           "MSE ↓",         -1, "eval_tuned", "mse"),
    ("coal_fired_boiler", "coal_fired_boiler",  "Coal-Fired Boiler", "MSE ↓",         -1, "eval_tuned", "mse"),
    ("mcmaster",          "mcmaster_soc",       "McMaster Battery",  "MAE %p ↓",      -1, "mcmaster",   "cell_macro_mae"),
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

# Okabe-Ito warm/cold palette: CPT (warm start) = Orange, Scratch (cold start) = Blue
C_L_CPT = "#D55E00"
C_L_SCR = "#0072B2"
C_S_CPT = "#E69F00"
C_S_SCR = "#56B4E9"
C_VAN_S = "#334155"
C_VAN_L = "#64748B"


def rel_gain_pct(val, ref, sgn):
    return sgn * (val - ref) / ref * 100.0


def load_all_vs_small_a0():
    sdf = pd.read_csv(SMALL_7TASK_CSV)
    van_df = pd.read_csv(VAN_CSV)
    van_l_raw = van_df[van_df["size"] == "large"].set_index("task")["vanilla_mean"].to_dict()
    van_b_raw = van_df[van_df["size"] == "base"].set_index("task")["vanilla_mean"].to_dict()

    # Common reference: Small Vanilla A0
    van_s = {}
    s_cpt = {n: [] for n in SMALL_BUDGETS}
    s_scr = {n: [] for n in SMALL_BUDGETS}
    van_l_g = {}
    van_b_g = {}
    for lkey, skey, _, _, sgn, _, _ in TASKS:
        sub = sdf[sdf["task"] == skey].set_index("N")
        r0 = sub.loc[SMALL_BUDGETS[0]]
        a0 = float(r0["A1_mean"] - sgn * r0["A1_vs_A0"])
        van_s[lkey] = a0
        van_l_g[lkey] = rel_gain_pct(float(van_l_raw[lkey]), a0, sgn)
        van_b_g[lkey] = rel_gain_pct(float(van_b_raw[lkey]), a0, sgn)
        for n in SMALL_BUDGETS:
            row = sub.loc[n]
            s_cpt[n].append(rel_gain_pct(float(row["A1_mean"]), a0, sgn))
            s_scr[n].append(rel_gain_pct(float(row["A2_mean"]), a0, sgn))

    def load_large_arm(prefix, budgets):
        data = {}
        for n in budgets:
            lab = f"{prefix}_N{n}"
            col = []
            for lkey, _, _, _, sgn, src, mkey in TASKS:
                if src == "eval_tuned":
                    vals = []
                    for s in (42, 43, 44, 45, 46):
                        rf = LARGE_ROOT / "eval_tuned" / lab / f"seed_{s}" / lkey / "results.json"
                        d = json.loads(rf.read_text())
                        v = d.get(mkey)
                        if v is None and isinstance(d.get("test"), dict):
                            v = d["test"].get(mkey)
                        vals.append(float(v))
                    val = float(np.mean(vals))
                elif src == "tc":
                    d = json.loads((LARGE_ROOT / "turning_chatter" / "oof" / f"emb__{lab}.json").read_text())
                    val = float(np.mean(d["chunk_fw_reps"]))
                elif src == "mcmaster":
                    df_mc = pd.read_csv(LARGE_ROOT / "mcmaster" / lab / "summary.csv")
                    val = float(df_mc.iloc[0]["cell_macro_mae"])
                col.append(rel_gain_pct(val, van_s[lkey], sgn))
            data[n] = col
        return pd.DataFrame(data, index=[t[0] for t in TASKS])

    idx = [t[0] for t in TASKS]
    return (
        load_large_arm("large_cpt_lr3e-4_s0", LARGE_CPT_BUDGETS),
        load_large_arm("large_scratch_lr3e-4_s0", LARGE_SCR_BUDGETS),
        pd.DataFrame(s_cpt, index=idx),
        pd.DataFrame(s_scr, index=idx),
        pd.Series(van_l_g),
        pd.Series(van_b_g),
    )


def spread_labels(y_vals, min_gap):
    order = np.argsort(y_vals)
    pos = np.array(y_vals, dtype=float)
    for _ in range(14):
        for k in range(len(order) - 1):
            i, j = order[k], order[k + 1]
            diff = pos[j] - pos[i]
            if diff < min_gap:
                shift = 0.5 * (min_gap - diff)
                pos[i] -= shift
                pos[j] += shift
    return pos


def main():
    l_cpt_g, l_scr_g, s_cpt_g, s_scr_g, van_l_g, van_b_g = load_all_vs_small_a0()

    l_cpt_m, l_scr_m = l_cpt_g.mean(axis=0), l_scr_g.mean(axis=0)
    s_cpt_m, s_scr_m = s_cpt_g.mean(axis=0), s_scr_g.mean(axis=0)

    l_cpt_b, l_scr_b = l_cpt_m.cummax(), l_scr_m.cummax()
    s_cpt_b, s_scr_b = s_cpt_m.cummax(), s_scr_m.cummax()

    print("=== Vanilla Size Comparison vs. Small Vanilla (A0 = 0%) ===")
    print(f"  Small Vanilla (40M, d=512) : +0.00%")
    print(f"  Base  Vanilla (125M, d=768): {van_b_g.mean():+.2f}%  " + ", ".join(f"{k}:{v:+.1f}%" for k, v in van_b_g.items()))
    print(f"  Large Vanilla (385M, d=1024): {van_l_g.mean():+.2f}%  " + ", ".join(f"{k}:{v:+.1f}%" for k, v in van_l_g.items()))

    print("\n=== ALL 7 Pure Mfg Tasks: Mean Relative Gain (%) vs. COMMON Small Vanilla (A0 = 0%) ===")
    for n in ALL_BUDGETS:
        lc_s = f"{l_cpt_b[n]:+6.2f}% (raw {l_cpt_m[n]:+6.2f}%)" if n in l_cpt_b.index else "      —            "
        ls_s = f"{l_scr_b[n]:+6.2f}% (raw {l_scr_m[n]:+6.2f}%)" if n in l_scr_b.index else "      —            "
        print(
            f"  N={n:6d} | "
            f"Large CPT={lc_s} | Large Scr={ls_s} | "
            f"Small CPT(3s)={s_cpt_b[n]:+6.2f}% (raw {s_cpt_m[n]:+6.2f}%) | "
            f"Small Scr(3s)={s_scr_b[n]:+6.2f}% (raw {s_scr_m[n]:+6.2f}%)"
        )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.1,
    })

    fig = plt.figure(figsize=(16.4, 10.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.55, 1.0, 1.0], hspace=0.45, wspace=0.30)

    # Top hero panel
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axhline(0.0, color=C_VAN_S, ls="--", lw=1.4, zorder=1)
    ax0.text(-0.28, 0.22, "Small Vanilla A0 (0.00%)", ha="left", va="bottom", fontsize=9.3, color=C_VAN_S, fontweight="bold")
    ax0.axhline(van_l_g.mean(), color=C_VAN_L, ls="-.", lw=1.2, alpha=0.8, zorder=1)
    ax0.text(-0.28, van_l_g.mean() - 0.25, f"Large Vanilla A0 ({van_l_g.mean():+.2f}%)", ha="left", va="top", fontsize=9.0, color=C_VAN_L, fontweight="bold")

    ax0.axvspan(5.5, 6.45, color="#F8FAFC", alpha=0.9, zorder=0)
    ax0.axvline(5.5, color="#CBD5E1", ls="--", lw=1.0, zorder=1)
    ax0.text(5.98, 4.4, "Large CPT 128k\n(running)", ha="center", va="top", fontsize=8.5, color="#64748B", style="italic")

    # Faint raw trajectories
    ax0.plot(X_LC, l_cpt_m.values, color=C_L_CPT, ls=":", lw=1.4, alpha=0.45, zorder=2)
    ax0.plot(X_LS, l_scr_m.values, color=C_L_SCR, ls=":", lw=1.4, alpha=0.45, zorder=2)
    ax0.plot(X_S, s_cpt_m.values, color=C_S_CPT, ls=":", lw=1.3, alpha=0.45, zorder=2)
    ax0.plot(X_S, s_scr_m.values, color=C_S_SCR, ls=":", lw=1.3, alpha=0.45, zorder=2)

    # Bold BSF curves
    ax0.plot(X_LC, l_cpt_b.values, color=C_L_CPT, ls="-",  lw=3.0, marker="o", ms=8,   zorder=5)
    ax0.plot(X_LS, l_scr_b.values, color=C_L_SCR, ls="-",  lw=3.0, marker="s", ms=8,   zorder=5)
    ax0.plot(X_S, s_cpt_b.values, color=C_S_CPT, ls="--", lw=2.5, marker="^", ms=7.5, zorder=4)
    ax0.plot(X_S, s_scr_b.values, color=C_S_SCR, ls="--", lw=2.5, marker="D", ms=6.8, zorder=4)

    pill = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88)

    for i in range(len(LARGE_CPT_BUDGETS)):
        if i == 0:
            ax0.text(X_LC[i], l_cpt_b.values[i] - 0.45, f"{l_cpt_b.values[i]:+.2f}%",
                     ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_L_CPT, bbox=pill)
        elif i < 5:
            ax0.text(X_LC[i], l_cpt_b.values[i] + 0.35, f"{l_cpt_b.values[i]:+.2f}%",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_L_CPT, bbox=pill)
        else:
            ax0.text(X_LC[i], l_cpt_b.values[i] + 0.38, f"Large CPT: {l_cpt_b.values[i]:+.2f}%",
                     ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_L_CPT, bbox=pill)

    for i in (0, 3, 4):
        if i == 4:
            ax0.text(X_LS[i] - 0.14, l_scr_b.values[i] + 0.45, f"{l_scr_b.values[i]:+.2f}%",
                     ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=C_L_SCR, bbox=pill)
        else:
            ax0.text(X_LS[i], l_scr_b.values[i] - 0.42, f"{l_scr_b.values[i]:+.2f}%",
                     ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_L_SCR, bbox=pill)

    end_y = spread_labels([l_scr_b.values[-1], s_cpt_b.values[-1], s_scr_b.values[-1]], min_gap=0.95)
    ax0.text(6.14, end_y[0], f"Large Scr: {l_scr_b.values[-1]:+.2f}%",
             ha="left", va="center", fontsize=9.3, fontweight="bold", color=C_L_SCR, bbox=pill)
    ax0.text(6.14, end_y[1], f"Small CPT (3s): {s_cpt_b.values[-1]:+.2f}%",
             ha="left", va="center", fontsize=9.3, fontweight="bold", color="#B45309", bbox=pill)
    ax0.text(6.14, end_y[2], f"Small Scr (3s): {s_scr_b.values[-1]:+.2f}%",
             ha="left", va="center", fontsize=9.3, fontweight="bold", color="#0284C7", bbox=pill)

    ax0.set_xticks(X_ALL)
    ax0.set_xticklabels(B_LABELS, fontweight="bold", fontsize=11)
    ax0.set_xlim(-0.35, 7.65)
    ax0.set_ylim(-9.8, 5.2)
    ax0.set_ylabel("7-Task Mean Rel. Gain\nvs. Small Vanilla A0 (%)")
    ax0.set_title("Common Baseline (Small Vanilla A0 = 0%): Best-so-far Relative Gain — Small (3-seed) vs. Large (lr=3e-4, s0)", fontsize=12.6, pad=10)
    ax0.grid(axis="y", ls="--", alpha=0.35)

    handles = [
        Line2D([0], [0], color=C_L_CPT, lw=3.0, ls="-",  marker="o", ms=7,   label="Large CPT (lr=3e-4, s0, 2k–64k) — BSF"),
        Line2D([0], [0], color=C_L_SCR, lw=3.0, ls="-",  marker="s", ms=7,   label="Large Scratch (lr=3e-4, s0, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_S_CPT, lw=2.5, ls="--", marker="^", ms=6.5, label="Small CPT (A1 lr=1e-3, 3-seed, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_S_SCR, lw=2.5, ls="--", marker="D", ms=6.0, label="Small Scratch (A2 lr=1e-3, 3-seed, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_VAN_S, lw=1.4, ls="--",                     label="Small Vanilla A0 (0%)  |  Dotted = Raw"),
        Line2D([0], [0], color=C_VAN_L, lw=1.2, ls="-.",                     label=f"Large Vanilla A0 ({van_l_g.mean():+.2f}%)"),
    ]
    ax0.legend(handles=handles, loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    # Bottom 7 panels
    positions = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2)]
    for (r, c), (lkey, _, title, mlabel, _, _, _) in zip(positions, TASKS):
        ax = fig.add_subplot(gs[r, c])
        lc = np.maximum.accumulate(l_cpt_g.loc[lkey].values)
        ls = np.maximum.accumulate(l_scr_g.loc[lkey].values)
        sc = np.maximum.accumulate(s_cpt_g.loc[lkey].values)
        ss = np.maximum.accumulate(s_scr_g.loc[lkey].values)

        ax.axhline(0.0, color=C_VAN_S, ls="--", lw=1.0, zorder=1)
        ax.axhline(van_l_g[lkey], color=C_VAN_L, ls="-.", lw=0.9, alpha=0.7, zorder=1)
        ax.axvline(5.5, color="#E2E8F0", ls="--", lw=0.9, zorder=1)
        ax.plot(X_LC, lc, color=C_L_CPT, ls="-",  lw=2.3, marker="o", ms=4.5, zorder=5)
        ax.plot(X_LS, ls, color=C_L_SCR, ls="-",  lw=2.3, marker="s", ms=4.5, zorder=5)
        ax.plot(X_S, sc, color=C_S_CPT, ls="--", lw=2.0, marker="^", ms=4.4, zorder=4)
        ax.plot(X_S, ss, color=C_S_SCR, ls="--", lw=2.0, marker="D", ms=4.0, zorder=4)

        ax.set_title(f"{title} ({mlabel})", fontsize=10.3)
        ax.set_xticks(X_ALL)
        ax.set_xticklabels(B_LABELS, fontsize=8.0)
        ax.grid(axis="y", ls="--", alpha=0.3)
        if c == 0:
            ax.set_ylabel("Rel. Gain vs. Small A0 (%)")

        ymin, ymax = ax.get_ylim()
        yspan = max(ymax - ymin, 1e-6)
        end_vals = [lc[-1], ls[-1], sc[-1], ss[-1]]
        adj_y = spread_labels(end_vals, 0.14 * yspan)
        ax.set_ylim(min(ymin, min(adj_y) - 0.08 * yspan), max(ymax, max(adj_y) + 0.08 * yspan))
        colors_txt = [C_L_CPT, C_L_SCR, "#B45309", "#0284C7"]
        for y_pos, raw_v, col in zip(adj_y, end_vals, colors_txt):
            ax.text(6.18, y_pos, f"{raw_v:+.1f}%", va="center", ha="left", fontsize=7.9, fontweight="bold", color=col, bbox=pill)
        ax.set_xlim(-0.3, 7.65)

    # 8th cell: Summary box
    ax_note = fig.add_subplot(gs[2, 3])
    ax_note.axis("off")
    note_txt = (
        "Common-Ruler BSF (Small A0 = 0%)\n"
        "────────────────────────────────\n"
        f"Large Vanilla A0 : {van_l_g.mean():+6.2f}%\n"
        f"Base  Vanilla A0 : {van_b_g.mean():+6.2f}%\n"
        f"Small Vanilla A0 :  +0.00%\n\n"
        "Best-so-far @ 64k (lr=3e-4):\n"
        f"  Large CPT      : {l_cpt_b[64000]:+6.2f}% (#1)\n"
        f"  Large Scratch  : {l_scr_b[64000]:+6.2f}% (#2)\n"
        f"  Small CPT (3s) : {s_cpt_b[64000]:+6.2f}%\n"
        f"  Small Scr (3s) : {s_scr_b[64000]:+6.2f}%\n\n"
        "• Large starts behind Small A0,\n"
        "  but overtakes Small after mfg\n"
        "  pretraining (CPT lr=3e-4 #1)."
    )
    ax_note.text(
        0.02, 0.96, note_txt, va="top", ha="left", fontsize=8.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.48", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1),
    )

    out_png = FIG_DIR / "small_vs_large_best_so_far_common_small_a0.png"
    out_pdf = FIG_DIR / "small_vs_large_best_so_far_common_small_a0.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_png, ARTIFACT_DIR / out_png.name)
    print(f"\nSaved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
