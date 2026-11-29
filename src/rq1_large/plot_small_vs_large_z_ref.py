#!/usr/bin/env python3
"""Visualize Large vs. Small Pooled z_ref (normalized by Small's per-task SD_seed).

Panels:
  (A) CPT vs. Scratch Pooled z_ref (7-Task Mean): Large (s0, 2k-64k) + w/o McMaster sensitivity vs. Small (3-seed, 2k-128k, with 95% bootstrap CI).
  (B) vs. Own Vanilla (A0) Best-so-far Pooled z_ref: Large CPT/Scratch vs. Small CPT/Scratch.
  (C) Per-task Large z_ref (CPT - Scratch) heatmap across all 7 pure manufacturing tasks & 6 budgets.
"""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

LARGE_ROOT = Path("/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/results")
VAN_CSV = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval/results/comparison_vs_vanilla.csv")
Q2TC_DIR = Path("/mnt/workspace/jaechan_lee/project/turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task")
SMALL_7TASK_CSV = Q2TC_DIR / "summary_7mfg_2k_to_128k_q2tc.csv"
SMALL_BSF_JSON = Q2TC_DIR / "best_so_far_results_q2tc.json"
FIG_DIR = LARGE_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/b1d60950-2d9b-44a9-a2c4-58b452bd0498")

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
LARGE_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000]
LARGE_SCR_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
SMALL_BUDGETS = ALL_BUDGETS
X_ALL = np.arange(len(ALL_BUDGETS))
X_L = X_ALL[:len(LARGE_BUDGETS)]
X_LS = X_ALL[:len(LARGE_SCR_BUDGETS)]
X_S = X_ALL[:len(SMALL_BUDGETS)]

# Load exact q2tc Small 7-task pooled 95% block-bootstrap CIs dynamically
_BSF_D = json.loads(SMALL_BSF_JSON.read_text())
SMALL_POOLED_CI = {int(r["N"]): (float(r["lo"]), float(r["hi"])) for r in _BSF_D["same_budget"]}

# Okabe-Ito warm/cold palette: CPT (warm start) = Orange, Scratch (cold start) = Blue
C_L_CPT = "#D55E00"
C_L_SCR = "#0072B2"
C_S_CPT = "#E69F00"
C_S_SCR = "#56B4E9"
C_SENS  = "#7C3AED"
C_VAN   = "#334155"


def load_data():
    df_s = pd.read_csv(SMALL_7TASK_CSV)
    sd_seed = {}
    for lkey, skey, _, _, _, _, _ in TASKS:
        sub = df_s[df_s["task"] == skey].set_index("N")
        vars_14 = np.concatenate([sub["A1_sd"].values ** 2, sub["A2_sd"].values ** 2])
        sd_seed[lkey] = float(np.sqrt(np.mean(vars_14)))

    van_df = pd.read_csv(VAN_CSV)
    large_a0 = {k: float(v) for k, v in van_df[van_df["size"] == "large"].set_index("task")["vanilla_mean"].items()}

    def load_large_arm(prefix, budgets):
        data = {}
        for n in budgets:
            lab = f"{prefix}_N{n}"
            col = []
            for lkey, _, _, _, _, src, mkey in TASKS:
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
                col.append(val)
            data[n] = col
        return pd.DataFrame(data, index=[t[0] for t in TASKS])

    l_cpt = load_large_arm("large_cpt_lr3e-4_s0", LARGE_BUDGETS)
    l_scr = load_large_arm("large_scratch_lr3e-4_s0", LARGE_SCR_BUDGETS)

    idx = [t[0] for t in TASKS]
    l_z_diff = pd.DataFrame(index=idx, columns=LARGE_BUDGETS, dtype=float)
    s_z_diff = pd.DataFrame(index=idx, columns=SMALL_BUDGETS, dtype=float)
    l_cpt_a0 = pd.DataFrame(index=idx, columns=LARGE_BUDGETS, dtype=float)
    l_scr_a0 = pd.DataFrame(index=idx, columns=LARGE_SCR_BUDGETS, dtype=float)
    s_cpt_a0 = pd.DataFrame(index=idx, columns=SMALL_BUDGETS, dtype=float)
    s_scr_a0 = pd.DataFrame(index=idx, columns=SMALL_BUDGETS, dtype=float)

    for lkey, skey, _, _, sgn, _, _ in TASKS:
        sd = sd_seed[lkey]
        sub = df_s[df_s["task"] == skey].set_index("N")
        for n in LARGE_BUDGETS:
            l_z_diff.loc[lkey, n] = sgn * (l_cpt.loc[lkey, n] - l_scr.loc[lkey, n]) / sd
            l_cpt_a0.loc[lkey, n] = sgn * (l_cpt.loc[lkey, n] - large_a0[lkey]) / sd
        for n in LARGE_SCR_BUDGETS:
            l_scr_a0.loc[lkey, n] = sgn * (l_scr.loc[lkey, n] - large_a0[lkey]) / sd
        for n in SMALL_BUDGETS:
            row = sub.loc[n]
            s_z_diff.loc[lkey, n] = float(row["z"])
            s_cpt_a0.loc[lkey, n] = float(row["A1_vs_A0"]) / sd
            s_scr_a0.loc[lkey, n] = float(row["A2_vs_A0"]) / sd

    return sd_seed, l_z_diff, s_z_diff, l_cpt_a0, l_scr_a0, s_cpt_a0, s_scr_a0


def main():
    sd_seed, l_z_diff, s_z_diff, l_cpt_a0, l_scr_a0, s_cpt_a0, s_scr_a0 = load_data()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.1,
    })

    fig = plt.figure(figsize=(15.5, 9.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.22)
    pill = dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.88)

    # ------------------------------------------------------------------
    # Panel A: CPT vs. Scratch Pooled z_ref (Large vs Small + w/o McMaster)
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    l_mean = l_z_diff.mean(axis=0).values
    l_nomcm = l_z_diff.drop(index="mcmaster").mean(axis=0).values
    s_mean = s_z_diff.mean(axis=0).values
    s_lo = np.array([SMALL_POOLED_CI[n][0] for n in SMALL_BUDGETS])
    s_hi = np.array([SMALL_POOLED_CI[n][1] for n in SMALL_BUDGETS])

    axA.axhspan(0, 6.2, color="#FFF7ED", alpha=0.40, zorder=0)
    axA.axhspan(-3.0, 0, color="#EFF6FF", alpha=0.40, zorder=0)
    axA.axhline(0.0, color=C_VAN, ls="--", lw=1.3, zorder=1)
    axA.axvspan(5.5, 6.45, color="#F1F5F9", alpha=0.75, zorder=0)
    axA.axvline(5.5, color="#CBD5E1", ls="--", lw=1.0, zorder=1)
    axA.text(5.98, 6.85, "Small only", ha="center", va="top", fontsize=8.3, color="#64748B", style="italic")

    # Small 95% bootstrap CI band + curve
    axA.fill_between(X_S, s_lo, s_hi, color=C_S_CPT, alpha=0.22, zorder=2)
    axA.plot(X_S, s_mean, color=C_S_CPT, ls="--", lw=2.4, marker="^", ms=7.0, zorder=4, label="Small z (3-seed mean ± 95% boot CI)")

    # Large w/o McMaster sensitivity curve
    axA.plot(X_L, l_nomcm, color=C_SENS, ls=":", lw=2.1, marker="d", ms=6.0, zorder=4, label="Large z_ref w/o McMaster (6-task, s0)")

    # Large 7-task curve
    axA.plot(X_L, l_mean, color=C_L_CPT, ls="-", lw=3.0, marker="o", ms=7.8, zorder=5, label="Large z_ref (7-task mean, lr=3e-4, s0)")

    # Value labels on Large 7-task (non-overlapping placements)
    for i, val in enumerate(l_mean):
        wins = int((l_z_diff.iloc[:, i] > 0).sum())
        if i == 3:  # 16k
            axA.text(X_L[i], val + 0.35, f"{val:+.2f}\n({wins}/7)", ha="center", va="bottom",
                     fontsize=8.2, fontweight="bold", color=C_L_CPT, bbox=pill)
        elif i == 4:  # 32k
            axA.text(X_L[i] + 0.14, val + 0.25, f"{val:+.2f}\n({wins}/7)", ha="left", va="bottom",
                     fontsize=8.2, fontweight="bold", color=C_L_CPT, bbox=pill)
        elif i == 5:  # 64k
            axA.text(X_L[i] + 0.12, val + 0.42, f"{val:+.2f}\n({wins}/7)", ha="left", va="bottom",
                     fontsize=8.2, fontweight="bold", color=C_L_CPT, bbox=pill)
        else:
            axA.text(X_L[i], val + 0.30, f"{val:+.2f}\n({wins}/7)", ha="center", va="bottom",
                     fontsize=8.2, fontweight="bold", color=C_L_CPT, bbox=pill)

    # Key Small labels
    axA.text(X_S[0], s_mean[0] - 0.55, f"{s_mean[0]:+.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#B45309")
    axA.text(X_S[5], s_mean[5] - 0.52, f"{s_mean[5]:+.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#B45309")
    axA.text(X_S[6], s_mean[6] - 0.52, f"{s_mean[6]:+.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#B45309")

    axA.text(0.02, 0.96, "▲ CPT better (+)", transform=axA.transAxes, ha="left", va="top", fontsize=8.6, fontweight="bold", color=C_L_CPT)
    axA.text(0.02, 0.04, "▼ Scratch better (−)", transform=axA.transAxes, ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=C_L_SCR)

    axA.set_xticks(X_ALL)
    axA.set_xticklabels(B_LABELS, fontweight="bold")
    axA.set_xlim(-0.45, 6.75)
    axA.set_ylim(-2.2, 7.15)
    axA.set_xlabel("Training Budget (Windows)")
    axA.set_ylabel("Pooled z_ref (Small SD_seed units)")
    axA.set_title("(A) CPT vs. Scratch: Pooled z_ref (Large lr=3e-4 vs Small, 7 Pure Mfg Tasks)", pad=9)
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel B: vs. Own Vanilla (A0) Best-so-far Pooled z_ref
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    lc_m, ls_m = l_cpt_a0.mean(axis=0).values, l_scr_a0.mean(axis=0).values
    sc_m, ss_m = s_cpt_a0.mean(axis=0).values, s_scr_a0.mean(axis=0).values
    lc_b, ls_b = np.maximum.accumulate(lc_m), np.maximum.accumulate(ls_m)
    sc_b, ss_b = np.maximum.accumulate(sc_m), np.maximum.accumulate(ss_m)

    axB.axhline(0.0, color=C_VAN, ls="--", lw=1.3, zorder=1)
    axB.text(-0.35, 0.16, "Own Vanilla A0 (0)", ha="left", va="bottom", fontsize=8.4, color=C_VAN, fontweight="bold")
    axB.axvspan(5.5, 6.45, color="#F1F5F9", alpha=0.75, zorder=0)
    axB.axvline(5.5, color="#CBD5E1", ls="--", lw=1.0, zorder=1)

    # Faint raw trajectories
    axB.plot(X_L, lc_m, color=C_L_CPT, ls=":", lw=1.3, alpha=0.45, zorder=2)
    axB.plot(X_LS, ls_m, color=C_L_SCR, ls=":", lw=1.3, alpha=0.45, zorder=2)
    axB.plot(X_S, sc_m, color=C_S_CPT, ls=":", lw=1.2, alpha=0.45, zorder=2)
    axB.plot(X_S, ss_m, color=C_S_SCR, ls=":", lw=1.2, alpha=0.45, zorder=2)

    # Bold Best-so-far curves
    axB.plot(X_L, lc_b, color=C_L_CPT, ls="-",  lw=2.9, marker="o", ms=7.2, zorder=5)
    axB.plot(X_LS, ls_b, color=C_L_SCR, ls="-",  lw=2.9, marker="s", ms=7.2, zorder=5)
    axB.plot(X_S, sc_b, color=C_S_CPT, ls="--", lw=2.3, marker="^", ms=6.6, zorder=4)
    axB.plot(X_S, ss_b, color=C_S_SCR, ls="--", lw=2.3, marker="D", ms=6.0, zorder=4)

    # End labels (non-overlapping placements)
    axB.text(X_L[-1], lc_b[-1] + 0.25, f"Large CPT: {lc_b[-1]:+.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_L_CPT, bbox=pill)
    axB.text(X_LS[-1] + 0.08, ls_b[-1] + 0.08, f"Large Scr:\n{ls_b[-1]:+.2f}", ha="left", va="center", fontsize=8.3, fontweight="bold", color=C_L_SCR, bbox=pill)
    axB.text(X_L[0], lc_b[0] + 0.24, f"{lc_b[0]:+.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_L_CPT)
    axB.text(X_LS[0], ls_b[0] - 0.28, f"{ls_b[0]:+.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_L_SCR)

    axB.text(X_S[-1], sc_b[-1] - 0.35, f"Small CPT/Scr:\n{sc_b[-1]:+.2f} / {ss_b[-1]:+.2f}", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#B45309", bbox=pill)

    axB.set_xticks(X_ALL)
    axB.set_xticklabels(B_LABELS, fontweight="bold")
    axB.set_xlim(-0.45, 7.15)
    axB.set_ylim(-3.1, 6.2)
    axB.set_xlabel("Training Budget (Windows)")
    axB.set_ylabel("7-Task Mean z_ref vs. Own A0")
    axB.set_title("(B) vs. Own Vanilla (A0): Best-so-far Pooled z_ref", pad=9)
    axB.grid(axis="y", ls="--", alpha=0.35)

    handlesB = [
        Line2D([0], [0], color=C_L_CPT, lw=2.9, ls="-",  marker="o", ms=6.5, label="Large CPT (lr=3e-4, s0) — BSF"),
        Line2D([0], [0], color=C_L_SCR, lw=2.9, ls="-",  marker="s", ms=6.5, label="Large Scratch (lr=3e-4, s0) — BSF"),
        Line2D([0], [0], color=C_S_CPT, lw=2.3, ls="--", marker="^", ms=6.0, label="Small CPT (3s) — BSF"),
        Line2D([0], [0], color=C_S_SCR, lw=2.3, ls="--", marker="D", ms=5.5, label="Small Scratch (3s) — BSF"),
        Line2D([0], [0], color=C_VAN,   lw=1.2, ls=":",                      label="Dotted = Raw trajectory"),
    ]
    axB.legend(handles=handlesB, loc="lower right", ncol=1, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel C: Per-task Large z_ref (CPT - Scratch) Heatmap
    # ------------------------------------------------------------------
    axC = fig.add_subplot(gs[1, :])
    mat = l_z_diff.values.astype(float)
    mean_row = mat.mean(axis=0, keepdims=True)
    nomcm_row = l_z_diff.drop(index="mcmaster").mean(axis=0).values[None, :]
    full_mat = np.vstack([mat, mean_row, nomcm_row])

    row_labels = [f"{t[2]} ({t[3]}, SD={sd_seed[t[0]]:.4f})" for t in TASKS] + [
        "7-Task Mean (All Pure Mfg)",
        "6-Task Mean (w/o McMaster)",
    ]

    # Symmetric color scale clipped at ±8 so McMaster (+17.7) does not wash out other tasks
    norm = TwoSlopeNorm(vmin=-8.0, vcenter=0.0, vmax=8.0)
    im = axC.imshow(np.clip(full_mat, -8.0, 8.0), cmap="RdBu_r", norm=norm, aspect="auto")

    # Separator line above summary rows
    axC.axhline(6.5, color="#0F172A", lw=2.2)

    for r in range(full_mat.shape[0]):
        for c in range(full_mat.shape[1]):
            v = full_mat[r, c]
            txt_color = "white" if abs(v) >= 4.8 else "#0F172A"
            weight = "bold" if r >= 7 or abs(v) >= 3.0 else "normal"
            axC.text(c, r, f"{v:+.2f}", ha="center", va="center", color=txt_color, fontsize=9.4, fontweight=weight)

    axC.set_xticks(np.arange(len(LARGE_BUDGETS)))
    axC.set_xticklabels(B_LABELS[:len(LARGE_BUDGETS)], fontweight="bold", fontsize=10.5)
    axC.set_yticks(np.arange(len(row_labels)))
    axC.set_yticklabels(row_labels, fontsize=9.2)
    for tick_lbl in axC.get_yticklabels()[7:]:
        tick_lbl.set_fontweight("bold")
    axC.set_xlabel("Large Training Budget (Windows)")
    axC.set_title("(C) Per-Task Large z_ref = (CPT − Scratch) / SD_seed_Small  [Color clipped at ±8; exact values shown]", pad=9)

    cbar = fig.colorbar(im, ax=axC, pad=0.015, fraction=0.025)
    cbar.set_label("z_ref (Small SD_seed units)", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "MOMENT Large (lr=3e-4, s0) vs. Small (3-Seed, Q2 TC): Pooled z_ref in Small SD_seed Reference Units",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.01,
        "Note: Both Large CPT and Large Scratch use peak lr=3e-4 (s0); each task's delta is scaled by Small's pooled training-seed SD (common reference ruler, not Large's own seed noise). "
        "Large CPT maintains positive z_ref (+5.04 at 2k → +0.51 at 64k, 5/7 tasks).",
        ha="center", va="bottom", fontsize=8.5, color="#475569", style="italic",
    )

    out_png = FIG_DIR / "small_vs_large_pooled_z_ref.png"
    out_pdf = FIG_DIR / "small_vs_large_pooled_z_ref.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_png, ARTIFACT_DIR / out_png.name)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")
    print(f"Copied to artifact dir: {ARTIFACT_DIR / out_png.name}")


if __name__ == "__main__":
    main()
