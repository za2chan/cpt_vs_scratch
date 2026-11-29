#!/usr/bin/env python3
"""Compare Best-so-far Relative Gain (%) vs. each size's own Vanilla (A0) on ALL 7 Pure Mfg Tasks:
MOMENT-1-Large (CPT lr=3e-4 s0 2k..64k, Scratch lr=3e-4 s0 2k..128k) vs.
MOMENT-1-Small (CPT A1 lr=1e-3 3-seed mean, Scratch A2 lr=1e-3 3-seed mean; 2k..128k).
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

# (large_key, small_csv_key, title, metric_label, sign, large_src, large_mkey)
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

# Okabe-Ito warm/cold palette: CPT (warm start) = Orange, Scratch (cold start) = Blue; Large = deep solid, Small = lighter dashed
C_L_CPT = "#D55E00"
C_L_SCR = "#0072B2"
C_S_CPT = "#E69F00"
C_S_SCR = "#56B4E9"
C_VAN   = "#334155"


def rel_gain_pct(val, van, sgn):
    return sgn * (val - van) / van * 100.0


def load_large_gains():
    van_df = pd.read_csv(VAN_CSV)
    van = van_df[van_df["size"] == "large"].set_index("task")["vanilla_mean"].to_dict()

    def load_arm(prefix, budgets):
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
                col.append(rel_gain_pct(val, float(van[lkey]), sgn))
            data[n] = col
        return pd.DataFrame(data, index=[t[0] for t in TASKS])

    return load_arm("large_cpt_lr3e-4_s0", LARGE_CPT_BUDGETS), load_arm("large_scratch_lr3e-4_s0", LARGE_SCR_BUDGETS)


def load_small_gains():
    df = pd.read_csv(SMALL_7TASK_CSV)
    cpt_data = {n: [] for n in SMALL_BUDGETS}
    scr_data = {n: [] for n in SMALL_BUDGETS}
    for lkey, skey, _, _, sgn, _, _ in TASKS:
        sub = df[df["task"] == skey].set_index("N")
        r0 = sub.loc[SMALL_BUDGETS[0]]
        a0 = float(r0["A1_mean"] - sgn * r0["A1_vs_A0"])
        for n in SMALL_BUDGETS:
            row = sub.loc[n]
            cpt_data[n].append(rel_gain_pct(float(row["A1_mean"]), a0, sgn))
            scr_data[n].append(rel_gain_pct(float(row["A2_mean"]), a0, sgn))
    idx = [t[0] for t in TASKS]
    return pd.DataFrame(cpt_data, index=idx), pd.DataFrame(scr_data, index=idx)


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
    l_cpt_g, l_scr_g = load_large_gains()
    s_cpt_g, s_scr_g = load_small_gains()

    l_cpt_m, l_scr_m = l_cpt_g.mean(axis=0), l_scr_g.mean(axis=0)
    s_cpt_m, s_scr_m = s_cpt_g.mean(axis=0), s_scr_g.mean(axis=0)

    l_cpt_b, l_scr_b = l_cpt_m.cummax(), l_scr_m.cummax()
    s_cpt_b, s_scr_b = s_cpt_m.cummax(), s_scr_m.cummax()

    print("=== ALL 7 Pure Mfg Tasks: Mean Relative Gain (%) vs. Own Vanilla (A0) ===")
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

    # Top hero panel spanning all 4 columns
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axhline(0.0, color=C_VAN, ls="--", lw=1.3, zorder=1)
    ax0.text(-0.28, 0.28, "Own Vanilla A0 (0%)", ha="left", va="bottom", fontsize=9.5, color=C_VAN, fontweight="bold")

    # Subtle shading for 128k (CPT 128k running)
    ax0.axvspan(5.5, 6.45, color="#F8FAFC", alpha=0.9, zorder=0)
    ax0.axvline(5.5, color="#CBD5E1", ls="--", lw=1.0, zorder=1)
    ax0.text(5.98, 9.0, "Large CPT 128k\n(running)", ha="center", va="top", fontsize=8.5, color="#64748B", style="italic")

    # Faint raw trajectories
    ax0.plot(X_LC, l_cpt_m.values, color=C_L_CPT, ls=":", lw=1.4, alpha=0.45, zorder=2)
    ax0.plot(X_LS, l_scr_m.values, color=C_L_SCR, ls=":", lw=1.4, alpha=0.45, zorder=2)
    ax0.plot(X_S, s_cpt_m.values, color=C_S_CPT, ls=":", lw=1.3, alpha=0.45, zorder=2)
    ax0.plot(X_S, s_scr_m.values, color=C_S_SCR, ls=":", lw=1.3, alpha=0.45, zorder=2)

    # Bold Best-so-far curves
    ax0.plot(X_LC, l_cpt_b.values, color=C_L_CPT, ls="-",  lw=3.0, marker="o", ms=8,   zorder=5)
    ax0.plot(X_LS, l_scr_b.values, color=C_L_SCR, ls="-",  lw=3.0, marker="s", ms=8,   zorder=5)
    ax0.plot(X_S, s_cpt_b.values, color=C_S_CPT, ls="--", lw=2.5, marker="^", ms=7.5, zorder=4)
    ax0.plot(X_S, s_scr_b.values, color=C_S_SCR, ls="--", lw=2.5, marker="D", ms=6.8, zorder=4)

    pill = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85)

    # Clean non-overlapping annotations on hero panel
    for i in range(len(LARGE_CPT_BUDGETS)):
        if i < 5:
            ax0.text(X_LC[i], l_cpt_b.values[i] + 0.45, f"{l_cpt_b.values[i]:+.2f}%",
                     ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_L_CPT)
        else:
            ax0.text(X_LC[i], l_cpt_b.values[i] + 0.48, f"Large CPT: {l_cpt_b.values[i]:+.2f}%",
                     ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_L_CPT, bbox=pill)
    for i in (0, 3, 4):
        if i == 3:
            ax0.text(X_LS[i] - 0.10, l_scr_b.values[i] + 0.55, f"{l_scr_b.values[i]:+.2f}%",
                     ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=C_L_SCR, bbox=pill)
        else:
            ax0.text(X_LS[i], l_scr_b.values[i] - 0.52, f"{l_scr_b.values[i]:+.2f}%",
                     ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_L_SCR, bbox=pill)

    # End labels at 128k
    ax0.text(6.14, l_scr_b.values[-1], f"Large Scr: {l_scr_b.values[-1]:+.2f}%",
             ha="left", va="center", fontsize=9.3, fontweight="bold", color=C_L_SCR, bbox=pill)
    s_end_y = spread_labels([s_cpt_b.values[-1], s_scr_b.values[-1]], min_gap=1.15)
    ax0.text(6.14, s_end_y[0], f"Small CPT (3s): {s_cpt_b.values[-1]:+.2f}%",
             ha="left", va="center", fontsize=9.3, fontweight="bold", color="#B45309", bbox=pill)
    ax0.text(6.14, s_end_y[1], f"Small Scr (3s): {s_scr_b.values[-1]:+.2f}%",
             ha="left", va="center", fontsize=9.3, fontweight="bold", color="#0284C7", bbox=pill)

    ax0.set_xticks(X_ALL)
    ax0.set_xticklabels(B_LABELS, fontweight="bold", fontsize=11)
    ax0.set_xlim(-0.35, 7.65)
    ax0.set_ylim(-8.8, 9.8)
    ax0.set_ylabel("7-Task Mean Rel. Gain\nvs. Own Vanilla A0 (%)")
    ax0.set_title("Small (3-Seed, 2k–128k) vs. Large (lr=3e-4, s0): Best-so-far Mean Relative Gain (All 7 Pure Mfg Tasks)", fontsize=13.0, pad=10)
    ax0.grid(axis="y", ls="--", alpha=0.35)

    handles = [
        Line2D([0], [0], color=C_L_CPT, lw=3.0, ls="-",  marker="o", ms=7,   label="Large CPT (lr=3e-4, s0, 2k–64k) — BSF"),
        Line2D([0], [0], color=C_L_SCR, lw=3.0, ls="-",  marker="s", ms=7,   label="Large Scratch (lr=3e-4, s0, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_S_CPT, lw=2.5, ls="--", marker="^", ms=6.5, label="Small CPT (A1 lr=1e-3, 3-seed mean, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_S_SCR, lw=2.5, ls="--", marker="D", ms=6.0, label="Small Scratch (A2 lr=1e-3, 3-seed mean, 2k–128k) — BSF"),
        Line2D([0], [0], color=C_VAN,   lw=1.3, ls="--",                     label="Own Vanilla A0 (0%)  |  Dotted = Raw"),
    ]
    ax0.legend(handles=handles, loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.9)

    # Bottom 7 panels: Per-task best-so-far
    positions = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2)]
    for (r, c), (lkey, _, title, mlabel, _, _, _) in zip(positions, TASKS):
        ax = fig.add_subplot(gs[r, c])
        lc = np.maximum.accumulate(l_cpt_g.loc[lkey].values)
        ls = np.maximum.accumulate(l_scr_g.loc[lkey].values)
        sc = np.maximum.accumulate(s_cpt_g.loc[lkey].values)
        ss = np.maximum.accumulate(s_scr_g.loc[lkey].values)

        ax.axhline(0.0, color=C_VAN, ls="--", lw=1.0, zorder=1)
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
            ax.set_ylabel("Rel. Gain (%)")

        ymin, ymax = ax.get_ylim()
        yspan = max(ymax - ymin, 1e-6)
        end_vals = [lc[-1], ls[-1], sc[-1], ss[-1]]
        adj_y = spread_labels(end_vals, 0.14 * yspan)
        ax.set_ylim(min(ymin, min(adj_y) - 0.08 * yspan), max(ymax, max(adj_y) + 0.08 * yspan))
        colors_txt = [C_L_CPT, C_L_SCR, "#B45309", "#0284C7"]
        for y_pos, raw_v, col in zip(adj_y, end_vals, colors_txt):
            ax.text(6.18, y_pos, f"{raw_v:+.1f}%", va="center", ha="left", fontsize=7.9, fontweight="bold", color=col, bbox=pill)
        ax.set_xlim(-0.3, 7.65)

    # 8th cell: Summary comparison box
    ax_note = fig.add_subplot(gs[2, 3])
    ax_note.axis("off")
    note_txt = (
        "7-Task BSF Summary (lr=3e-4)\n"
        "──────────────────────────\n"
        "Large (s0, @ 64k):\n"
        f"  CPT     : {l_cpt_b[64000]:+6.2f}%\n"
        f"  Scratch : {l_scr_b[64000]:+6.2f}% (128k: {l_scr_b[128000]:+5.2f}%)\n"
        f"  CPT−Scr : {l_cpt_b[64000] - l_scr_b[64000]:+5.2f}%p\n\n"
        "Small (3-seed, @ 64k / 128k):\n"
        f"  CPT     : {s_cpt_b[64000]:+5.2f}% / {s_cpt_b[128000]:+5.2f}%\n"
        f"  Scratch : {s_scr_b[64000]:+5.2f}% / {s_scr_b[128000]:+5.2f}%\n"
        f"  CPT−Scr : {s_cpt_b[64000] - s_scr_b[64000]:+5.2f} / {s_cpt_b[128000] - s_scr_b[128000]:+5.2f}%p\n\n"
        "• All 7 pure mfg tasks (Q2 TC).\n"
        "• Normalized to own Vanilla A0."
    )
    ax_note.text(
        0.02, 0.96, note_txt, va="top", ha="left", fontsize=8.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1),
    )

    out_png = FIG_DIR / "small_vs_large_best_so_far_rel_gain.png"
    out_pdf = FIG_DIR / "small_vs_large_best_so_far_rel_gain.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_png, ARTIFACT_DIR / out_png.name)
    print(f"\nSaved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
