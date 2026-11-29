#!/usr/bin/env python3
"""Plot Ground Truth vs. Model Predictions on the forecasting horizon (예측 구간)
for MOMENT-1-Large Scratch 64k (lr=3e-4, s0) vs. MOMENT-1-Large Vanilla (A0)
on both manufacturing forecasting tasks: Samyang (H=6) and Coal-Fired Boiler (H=180).
"""
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SCR_ROOT = Path("/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/results/eval_tuned/large_scratch_lr3e-4_s0_N64000")
VAN_ROOT = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval/results/eval_tuned/vanilla_large")
DATA_ROOT = Path("/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/results/eval_tuned/data")
FIG_DIR = Path("/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k/results/figures")
ARTIFACT_DIR = Path("/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/68b4f5b6-8026-4837-9460-b8292c4f4faa")
SEEDS = (42, 43, 44, 45, 46)

# Colorblind-safe Okabe-Ito palette (consistent with paper: Vanilla = Slate, Scratch = Cold Blue)
C_GT  = "#0F172A"  # deep slate/black for ground truth
C_VAN = "#64748B"  # neutral slate for Large Vanilla A0
C_SCR = "#0072B2"  # cold blue for Large Scratch 64k


def load_task(task: str):
    gt = np.load(SCR_ROOT / "seed_42" / task / "ground_truth.npy")[:, 0, :]  # (N, H)
    scr = np.stack([np.load(SCR_ROOT / f"seed_{s}" / task / "predictions.npy")[:, 0, :] for s in SEEDS], axis=0)
    van = np.stack([np.load(VAN_ROOT / f"seed_{s}" / task / "predictions.npy")[:, 0, :] for s in SEEDS], axis=0)
    meta = json.loads((DATA_ROOT / task / "data.json").read_text())
    return gt, van, scr, meta


def pick_windows(gt, van, scr):
    """Return 6 (idx, tag) pairs:
    - 3 evenly spaced unbiased windows (15%, 50%, 85%)
    - 3 diagnostic windows: Best Scratch-64k gain, Median diff, Best Vanilla gain
    Avoids duplicates while preserving clear labels.
    """
    N = gt.shape[0]
    van_wmse = ((van - gt[None]) ** 2).mean(axis=(0, 2))
    scr_wmse = ((scr - gt[None]) ** 2).mean(axis=(0, 2))
    diff = van_wmse - scr_wmse  # >0 means Scratch 64k is better

    used = set()
    selected = []

    # Row 2: 3 evenly spaced across the test set
    for frac, lbl in [(0.15, "Test 15%"), (0.50, "Test 50%"), (0.85, "Test 85%")]:
        idx = int(round(frac * (N - 1)))
        used.add(idx)
        selected.append((idx, lbl))

    # Row 3: Best Scratch win (98th pct / max), Median, Best Vanilla win (2nd pct / min)
    order = np.argsort(diff)
    def pick_near(rank_idx):
        for offset in range(N):
            for sign in (0, 1, -1):
                k = rank_idx + sign * offset
                if 0 <= k < N and int(order[k]) not in used:
                    used.add(int(order[k]))
                    return int(order[k])
        return int(order[rank_idx])

    idx_scr_best = pick_near(N - 1)
    idx_med      = pick_near(N // 2)
    idx_van_best = pick_near(0)

    selected.append((idx_scr_best, "Largest Scratch Gain"))
    selected.append((idx_med,      "Median Diff"))
    selected.append((idx_van_best, "Largest Vanilla Gain"))
    return selected, van_wmse, scr_wmse


def plot_task(task: str, title_name: str, stitch_h: int):
    gt, van, scr, meta = load_task(task)
    N, H = gt.shape
    target_col = meta.get("target", "")

    van_mean, van_std = van.mean(axis=0), van.std(axis=0)
    scr_mean, scr_std = scr.mean(axis=0), scr.std(axis=0)

    # Per-horizon MSE (5 seeds)
    van_hmse_s = ((van - gt[None]) ** 2).mean(axis=1)  # (5, H)
    scr_hmse_s = ((scr - gt[None]) ** 2).mean(axis=1)  # (5, H)
    van_hmse_m, van_hmse_sd = van_hmse_s.mean(axis=0), van_hmse_s.std(axis=0)
    scr_hmse_m, scr_hmse_sd = scr_hmse_s.mean(axis=0), scr_hmse_s.std(axis=0)

    overall_van = float(van_hmse_m.mean())
    overall_scr = float(scr_hmse_m.mean())
    rel_gain = (overall_van - overall_scr) / overall_van * 100.0

    selected, van_wmse, scr_wmse = pick_windows(gt, van, scr)
    win_rate = float(((van_wmse - scr_wmse) > 0).mean() * 100.0)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
    })

    fig = plt.figure(figsize=(16.5, 11.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1.0, 1.0], hspace=0.44, wspace=0.25)

    # ── Top-left (2 cols): Stitched test-set trajectory at horizon = stitch_h ──
    ax_ov = fig.add_subplot(gs[0, :2])
    h_idx = stitch_h - 1
    t_ov = np.arange(N) + stitch_h
    gt_ov = gt[:, h_idx]
    van_ov_m, van_ov_s = van_mean[:, h_idx], van_std[:, h_idx]
    scr_ov_m, scr_ov_s = scr_mean[:, h_idx], scr_std[:, h_idx]

    lw_ov = 1.6 if N < 500 else 0.95
    ax_ov.plot(t_ov, gt_ov, color=C_GT, lw=lw_ov * 1.15, label="Ground Truth", zorder=4)
    ax_ov.plot(t_ov, van_ov_m, color=C_VAN, lw=lw_ov, alpha=0.88, label="Large Vanilla (5-seed mean)", zorder=3)
    ax_ov.plot(t_ov, scr_ov_m, color=C_SCR, lw=lw_ov, alpha=0.92, label="Large Scratch 64k (5-seed mean)", zorder=5)
    if N < 500:
        ax_ov.fill_between(t_ov, van_ov_m - van_ov_s, van_ov_m + van_ov_s, color=C_VAN, alpha=0.14, zorder=2)
        ax_ov.fill_between(t_ov, scr_ov_m - scr_ov_s, scr_ov_m + scr_ov_s, color=C_SCR, alpha=0.16, zorder=2)

    # Mark selected window locations on overview (stagger nearby labels)
    for k, (w_idx, tag) in enumerate(selected):
        ax_ov.axvline(w_idx + stitch_h, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ymin_ov, ymax_ov = ax_ov.get_ylim()
    yspan_ov = ymax_ov - ymin_ov
    ax_ov.set_ylim(ymin_ov, ymax_ov + 0.14 * yspan_ov)
    placed_x = []
    for k, (w_idx, _) in enumerate(selected):
        x_pos = w_idx + stitch_h
        bump = any(abs(x_pos - px) < 0.04 * N for px in placed_x)
        y_lbl = ymax_ov + (0.075 if bump else 0.015) * yspan_ov
        placed_x.append(x_pos)
        ax_ov.text(x_pos, y_lbl, f"#{k+1}",
                   ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#475569")

    ax_ov.set_title(
        f"Full Test Set Stitched Forecast (h={stitch_h}/{H}, N={N}) — "
        f"Van={overall_van:.4f} vs. Scr64k={overall_scr:.4f} ({rel_gain:+.1f}%, Win {win_rate:.1f}%)",
        fontsize=10.2,
    )
    ax_ov.set_xlabel("Test Time Step")
    ax_ov.set_ylabel("Standardized Target Value")
    ax_ov.grid(axis="y", ls="--", alpha=0.30)

    # ── Top-right (1 col): Per-horizon MSE curve ──
    ax_hm = fig.add_subplot(gs[0, 2])
    hs = np.arange(1, H + 1)
    mk = "o" if H <= 12 else None
    ax_hm.plot(hs, van_hmse_m, color=C_VAN, lw=2.2, marker=mk, ms=5.5, label=f"Large Vanilla ({overall_van:.4f})")
    ax_hm.fill_between(hs, van_hmse_m - van_hmse_sd, van_hmse_m + van_hmse_sd, color=C_VAN, alpha=0.15)
    ax_hm.plot(hs, scr_hmse_m, color=C_SCR, lw=2.2, marker=mk, ms=5.5, label=f"Large Scratch 64k ({overall_scr:.4f})")
    ax_hm.fill_between(hs, scr_hmse_m - scr_hmse_sd, scr_hmse_m + scr_hmse_sd, color=C_SCR, alpha=0.18)
    ax_hm.set_title(f"Per-Horizon MSE (h = 1 .. {H}, 5-seed mean ± std)")
    ax_hm.set_xlabel("Forecast Horizon Step (h)")
    ax_hm.set_ylabel("MSE ↓")
    if H <= 12:
        ax_hm.set_xticks(hs)
    ax_hm.grid(True, ls="--", alpha=0.30)
    ax_hm.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    # ── Rows 2 & 3: 6 individual prediction-horizon windows ──
    positions = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    for k, ((r, c), (w_idx, tag)) in enumerate(zip(positions, selected)):
        ax = fig.add_subplot(gs[r, c])
        y_gt = gt[w_idx]
        y_vm, y_vs = van_mean[w_idx], van_std[w_idx]
        y_sm, y_ss = scr_mean[w_idx], scr_std[w_idx]

        mk_w = "o" if H <= 12 else None
        ms_w = 5.0 if H <= 12 else 0
        ax.plot(hs, y_gt, color=C_GT,  lw=2.2, marker=mk_w, ms=ms_w, zorder=5, label="Ground Truth")
        ax.plot(hs, y_vm, color=C_VAN, lw=1.9, ls="--", marker=mk_w, ms=ms_w * 0.85, zorder=4, label="Large Vanilla")
        ax.fill_between(hs, y_vm - y_vs, y_vm + y_vs, color=C_VAN, alpha=0.15, zorder=2)
        ax.plot(hs, y_sm, color=C_SCR, lw=2.1, ls="-",  marker=mk_w, ms=ms_w * 0.85, zorder=6, label="Large Scratch 64k")
        ax.fill_between(hs, y_sm - y_ss, y_sm + y_ss, color=C_SCR, alpha=0.18, zorder=3)

        v_m = float(van_wmse[w_idx])
        s_m = float(scr_wmse[w_idx])
        better = "Scr better" if s_m < v_m else "Van better"
        badge_col = "#B45309" if s_m < v_m else "#0369A1"

        ax.set_title(f"#{k+1} [{tag}] (win={w_idx})\nVan MSE={v_m:.4f} | Scr MSE={s_m:.4f} ({better})",
                     fontsize=9.6, color="#1E293B")
        if H <= 12:
            ax.set_xticks(hs)
        ax.grid(True, ls="--", alpha=0.30)
        if r == 2:
            ax.set_xlabel("Forecast Horizon Step (h)")
        if c == 0:
            ax.set_ylabel("Standardized Value")

    # Shared figure title & legend
    fig.suptitle(
        f"{title_name} ({target_col}, H={H}) — Prediction Horizon: Ground Truth vs. Large Vanilla vs. Large Scratch 64k",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    handles = [
        Line2D([0], [0], color=C_GT,  lw=2.4, ls="-",  label="Ground Truth"),
        Line2D([0], [0], color=C_VAN, lw=2.1, ls="--", label="MOMENT-1-Large Vanilla A0 (5-seed mean ± 1σ)"),
        Line2D([0], [0], color=C_SCR, lw=2.3, ls="-",  label="MOMENT-1-Large Scratch 64k lr=3e-4 s0 (5-seed mean ± 1σ)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"forecast_pred_vs_gt_{task}_large_scratch64k_vs_vanilla.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    art_png = ARTIFACT_DIR / out_png.name
    shutil.copy2(out_png, art_png)
    print(f"Saved: {out_png}")
    print(f"Copied: {art_png}")
    return out_png, art_png


def main():
    plot_task("samyang", "Samyang", stitch_h=1)
    plot_task("coal_fired_boiler", "Coal-Fired Boiler", stitch_h=90)


if __name__ == "__main__":
    main()
