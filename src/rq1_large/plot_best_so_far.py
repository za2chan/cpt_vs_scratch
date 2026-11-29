#!/usr/bin/env python3
"""Plot Best-so-far Relative Gain (%) vs. Vanilla MOMENT-1-Large:
Large CPT (2k..64k, lr=3e-4, s0) vs. Large Scratch (2k..128k, lr=3e-4, s0).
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

ROOT = Path("/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/results")
VAN_CSV = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval/results/comparison_vs_vanilla.csv")
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/5dfbf33a-25ed-4410-bd7f-9e48f15cd6ac")

TASKS = [
    ("tep",               "TEP",               "Macro-F1 ↑",   +1, "eval_tuned", "macro_f1"),
    ("sk_chemical",       "SK Chemical",       "Macro-F1 ↑",   +1, "eval_tuned", "macro_f1"),
    ("hydraulic_system",  "Hydraulic System",  "Macro-F1 ↑",   +1, "eval_tuned", "macro_f1"),
    ("turning_chatter",   "Turning Chatter",   "chunk_fw F1 ↑", +1, "tc",         "chunk_fw"),
    ("samyang",           "Samyang",           "MSE ↓",        -1, "eval_tuned", "mse"),
    ("coal_fired_boiler", "Coal-Fired Boiler", "MSE ↓",        -1, "eval_tuned", "mse"),
    ("mcmaster",          "McMaster Battery",  "MAE ↓",        -1, "mcmaster",   "cell_macro_mae"),
]

ALL_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
B_LABELS = ["2k", "4k", "8k", "16k", "32k", "64k", "128k"]
X_ALL = np.arange(len(ALL_BUDGETS))

CPT_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000]
SCR_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]

C_CPT = "#D55E00"  # Warm start (CPT) -> Orange
C_SCR = "#0072B2"  # Cold start (Scratch) -> Blue
C_VAN = "#334155"


def load_vanilla():
    df = pd.read_csv(VAN_CSV)
    sub = df[df["size"] == "large"].set_index("task")
    return {t[0]: float(sub.loc[t[0], "vanilla_mean"]) for t in TASKS}


def load_arm_metrics(prefix, budgets):
    out = {t[0]: {} for t in TASKS}
    for n in budgets:
        lab = f"{prefix}_N{n}"
        for tkey, _, _, _, src, mkey in TASKS:
            if src == "eval_tuned":
                vals = []
                for s in (42, 43, 44, 45, 46):
                    rf = ROOT / "eval_tuned" / lab / f"seed_{s}" / tkey / "results.json"
                    d = json.loads(rf.read_text())
                    v = d.get(mkey)
                    if v is None and isinstance(d.get("test"), dict):
                        v = d["test"].get(mkey)
                    vals.append(float(v))
                out[tkey][n] = float(np.mean(vals))
            elif src == "tc":
                d = json.loads((ROOT / "turning_chatter" / "oof" / f"emb__{lab}.json").read_text())
                out[tkey][n] = float(np.mean(d["chunk_fw_reps"]))
            elif src == "mcmaster":
                df_mc = pd.read_csv(ROOT / "mcmaster" / lab / "summary.csv")
                out[tkey][n] = float(df_mc.iloc[0]["cell_macro_mae"])
    return out


def rel_gain_pct(val, van, sgn):
    return sgn * (val - van) / van * 100.0


def main():
    van = load_vanilla()
    cpt_raw = load_arm_metrics("large_cpt_lr3e-4_s0", CPT_BUDGETS)
    scr_raw = load_arm_metrics("large_scratch_lr3e-4_s0", SCR_BUDGETS)

    cpt_g = pd.DataFrame(
        {n: [rel_gain_pct(cpt_raw[t][n], van[t], sgn) for t, _, _, sgn, _, _ in TASKS] for n in CPT_BUDGETS},
        index=[t[0] for t in TASKS],
    )
    scr_g = pd.DataFrame(
        {n: [rel_gain_pct(scr_raw[t][n], van[t], sgn) for t, _, _, sgn, _, _ in TASKS] for n in SCR_BUDGETS},
        index=[t[0] for t in TASKS],
    )

    cpt_mean = cpt_g.mean(axis=0)
    scr_mean = scr_g.mean(axis=0)
    cpt_bsf = cpt_mean.cummax()
    scr_bsf = scr_mean.cummax()

    print("=== 7-Task Mean Relative Gain (%) vs. Vanilla MOMENT-Large (CPT lr=3e-4) ===")
    for n in ALL_BUDGETS:
        cm = f"{cpt_mean[n]:+.2f}%" if n in cpt_mean.index else "  (running)"
        cb = f"{cpt_bsf[n]:+.2f}%" if n in cpt_bsf.index else "  (running)"
        sm = f"{scr_mean[n]:+.2f}%" if n in scr_mean.index else "  (running)"
        sb = f"{scr_bsf[n]:+.2f}%" if n in scr_bsf.index else "  (running)"
        print(f"  N={n:6d} | CPT raw={cm:>11s}, BSF={cb:>11s} | Scratch raw={sm:>11s}, BSF={sb:>11s}")

    print("\n=== Per-Task Relative Gain (%) at each budget ===")
    print("-- CPT --")
    print(cpt_g.round(2).to_string())
    print("-- Scratch --")
    print(scr_g.round(2).to_string())

    # Plot
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.1,
    })

    fig = plt.figure(figsize=(15.5, 9.8))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.45, 1.0, 1.0], hspace=0.45, wspace=0.28)

    # Top hero panel spanning all 4 columns
    ax0 = fig.add_subplot(gs[0, :])
    x_cpt = X_ALL[:len(CPT_BUDGETS)]
    x_scr = X_ALL[:len(SCR_BUDGETS)]

    ax0.axhline(0.0, color=C_VAN, ls="--", lw=1.4, zorder=1)
    ax0.text(-0.28, 0.22, "Vanilla MOMENT-Large (0%)", ha="left", va="bottom", fontsize=9.5, color=C_VAN, fontweight="bold")

    # Faint raw trajectories
    ax0.plot(x_cpt, cpt_mean.values, color=C_CPT, ls=":", lw=1.6, alpha=0.55, marker="o", ms=4.5, zorder=2)
    ax0.plot(x_scr, scr_mean.values, color=C_SCR, ls=":", lw=1.6, alpha=0.55, marker="s", ms=4.5, zorder=2)

    # Bold Best-so-far curves
    ax0.plot(x_cpt, cpt_bsf.values, color=C_CPT, ls="-", lw=3.0, marker="o", ms=8, zorder=4, label="Large CPT (lr=3e-4, s0) — Best-so-far")
    ax0.plot(x_scr, scr_bsf.values, color=C_SCR, ls="-", lw=3.0, marker="s", ms=8, zorder=4, label="Large Scratch (lr=3e-4, s0) — Best-so-far")

    # Annotations for BSF points
    for i, v in enumerate(cpt_bsf.values):
        ax0.text(x_cpt[i], v + 0.42, f"{v:+.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_CPT)
    for i, v in enumerate(scr_bsf.values):
        if i in (0, 3, 6):
            ax0.text(x_scr[i], v - 0.55, f"{v:+.2f}%", ha="center", va="top", fontsize=10, fontweight="bold", color=C_SCR)
        elif i in (4, 5):
            ax0.text(x_scr[i], v - 0.55, f"{v:+.2f}%", ha="center", va="top", fontsize=10, fontweight="bold", color=C_SCR)

    ax0.set_xticks(X_ALL)
    ax0.set_xticklabels(B_LABELS, fontweight="bold", fontsize=11)
    ax0.set_xlim(-0.35, 6.45)
    ax0.set_ylim(-5.2, 9.6)
    ax0.set_ylabel("7-Task Mean Rel. Gain\nvs. Vanilla Large (%)")
    ax0.set_title("MOMENT-1-Large (lr=3e-4): Best-so-far Mean Relative Gain vs. Vanilla (7 Pure Mfg Tasks, s0)", fontsize=13.5, pad=10)
    ax0.grid(axis="y", ls="--", alpha=0.35)

    handles = [
        Line2D([0], [0], color=C_CPT, lw=3.0, marker="o", ms=7, label="Large CPT (lr=3e-4) — Best-so-far (solid) / Raw (dotted)"),
        Line2D([0], [0], color=C_SCR, lw=3.0, marker="s", ms=7, label="Large Scratch (lr=3e-4) — Best-so-far (solid) / Raw (dotted)"),
        Line2D([0], [0], color=C_VAN, lw=1.4, ls="--", label="Vanilla MOMENT-Large (0%)"),
    ]
    ax0.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10)

    # Bottom 7 panels: Per-task best-so-far
    positions = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2)]
    for (r, c), (tkey, title, mlabel, _, _, _) in zip(positions, TASKS):
        ax = fig.add_subplot(gs[r, c])
        cg = cpt_g.loc[tkey].values
        sg = scr_g.loc[tkey].values
        cg_b = np.maximum.accumulate(cg)
        sg_b = np.maximum.accumulate(sg)

        ax.axhline(0.0, color=C_VAN, ls="--", lw=1.1, zorder=1)
        ax.plot(x_cpt, cg, color=C_CPT, ls=":", lw=1.2, alpha=0.5, zorder=2)
        ax.plot(x_scr, sg, color=C_SCR, ls=":", lw=1.2, alpha=0.5, zorder=2)
        ax.plot(x_cpt, cg_b, color=C_CPT, ls="-", lw=2.3, marker="o", ms=5, zorder=4)
        ax.plot(x_scr, sg_b, color=C_SCR, ls="-", lw=2.3, marker="s", ms=5, zorder=4)

        ax.set_title(f"{title} ({mlabel})", fontsize=10.8)
        ax.set_xticks(X_ALL)
        ax.set_xticklabels(B_LABELS, fontsize=9)
        ax.set_xlim(-0.3, 5.3)
        ax.grid(axis="y", ls="--", alpha=0.3)
        if c == 0:
            ax.set_ylabel("Rel. Gain (%)")

        # Annotate end BSF values with anti-overlap offset
        ymin, ymax = ax.get_ylim()
        yspan = max(ymax - ymin, 1e-6)
        y_c, y_s = float(cg_b[-1]), float(sg_b[-1])
        min_gap = 0.14 * yspan
        if abs(y_c - y_s) < min_gap:
            mid = 0.5 * (y_c + y_s)
            if y_c >= y_s:
                y_c, y_s = mid + 0.55 * min_gap, mid - 0.55 * min_gap
            else:
                y_s, y_c = mid + 0.55 * min_gap, mid - 0.55 * min_gap
        ax.text(6.18, y_c, f"{cg_b[-1]:+.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=C_CPT)
        ax.text(6.18, y_s, f"{sg_b[-1]:+.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=C_SCR)
        ax.set_xlim(-0.3, 7.35)

    # Empty 8th cell: concise summary box
    ax_note = fig.add_subplot(gs[2, 3])
    ax_note.axis("off")
    note_txt = (
        "Summary @ 64k (Iso-Step, lr=3e-4)\n"
        "──────────────────────────────\n"
        f"CPT Best-so-far    : {cpt_bsf[64000]:+.2f}%\n"
        f"Scratch Best-so-far: {scr_bsf[64000]:+.2f}%\n"
        f"Gap (CPT − Scr)    : {cpt_bsf[64000] - scr_bsf[64000]:+.2f}%p\n"
        f"  (vs. @ 32k       : {cpt_bsf[32000] - scr_bsf[32000]:+.2f}%p)\n"
        f"Scratch BSF @ 128k : {scr_bsf[128000]:+.2f}%\n\n"
        "Notes:\n"
        "• Matched peak LR (3e-4, s0).\n"
        "• Top: single-checkpoint BSF\n"
        "  of 7-task mean rel. gain.\n"
        "• Bottom: per-task BSF (solid)\n"
        "  & raw (dotted).\n"
        "• CPT leads through 64k."
    )
    ax_note.text(
        0.04, 0.95, note_txt, va="top", ha="left", fontsize=9.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1)
    )

    out_png = FIG_DIR / "large_best_so_far_rel_gain.png"
    out_pdf = FIG_DIR / "large_best_so_far_rel_gain.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    shutil.copy2(out_png, ARTIFACT_DIR / "large_best_so_far_rel_gain.png")
    print(f"\nSaved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
