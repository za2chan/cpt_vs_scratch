#!/usr/bin/env python
"""Training-curve / convergence check for the 14 pretraining conditions (read-only on runs/main).
WSD schedule: shared stable trunk (step 0-14399, peak LR) + per-budget decay branch (0.9N -> N).
RM_CPT N016000 decay branch is taken from runs/recover (the original model file is unreadable; same trunk state).
Outputs results/training_curves/: curves_by_condition.png (14 panels, 5 budget branches on one plane),
curves_budget16k_overlay.png, val_vs_budget.png, convergence_summary.csv, val_by_budget.csv.
Run: nomax_env python scripts/40_training_curves.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = Path('/mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy/runs')
OUT = Path(__file__).resolve().parents[1] / 'results' / 'training_curves'
CORP = ['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB']
BUD = [1000, 2000, 4000, 8000, 16000]
COL = dict(zip(BUD, ['#4C78A8', '#59A14F', '#F28E2B', '#E15759', '#7B4FA0']))
W = 200  # smoothing window (steps)


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


def logdir(run, N=None):
    if run == 'RM_CPT_s0_lr1e-3' and N == 16000:
        return RUNS / 'recover' / run / 'logs'
    return RUNS / 'main' / run / 'logs'


def smooth(x, w=W):
    return pd.Series(x).rolling(w, min_periods=max(10, w // 4)).mean().to_numpy()


def load(run):
    st = jl(logdir(run) / 'steps_stable.jsonl')
    br = {N: jl(logdir(run, N) / f'steps_decay_N{N:06d}.jsonl') for N in BUD}
    val = jl(logdir(run) / 'val_full.jsonl')
    if run == 'RM_CPT_s0_lr1e-3':
        val = pd.concat([val[val.phase != 'decay_N016000'], jl(logdir(run, 16000) / 'val_full.jsonl')])
    rmb = {N: json.load(open(logdir(run, N) / f'val_rmb_model_N{N:06d}.json')) for N in BUD}
    return st, br, val, rmb


def branch_curve(st, b, N):
    """full trajectory for budget N: trunk steps < 0.9N + decay branch."""
    t = st[st.step < b.step.min()]
    return pd.concat([t, b])[['step', 'loss', 'lr', 'grad_norm', 'clipped']].reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {(c, a): load(f'{c}_{a}_s0_lr1e-3') for c in CORP for a in ('CPT', 'SCR')}
    rows, vrows = [], []
    fig, axes = plt.subplots(7, 2, figsize=(13, 24), sharex=True)
    for i, c in enumerate(CORP):
        for j, a in enumerate(('CPT', 'SCR')):
            st, br, val, rmb = data[(c, a)]; ax = axes[i, j]
            ax.plot(st.step, smooth(st.loss), color='#888', lw=1.0, label='stable trunk (peak LR)')
            for N in BUD:
                cur = branch_curve(st, br[N], N); m = (cur.step >= br[N].step.min() - W).to_numpy()
                ax.plot(cur.step[m], smooth(cur.loss.to_numpy())[m], color=COL[N], lw=1.4, label=f'decay → {N // 1000}k')
                v = val[val.phase == f'decay_N{N:06d}']
                ax.scatter(v.step, v.val_loss, color=COL[N], marker='o', s=28, edgecolor='k', zorder=5)
            vs = val[val.phase == 'stable']; ax.scatter(vs.step, vs.val_loss, color='white', edgecolor='#444', marker='s', s=22, zorder=5, label='common R+M+B val (trunk)')
            lo = np.nanpercentile(smooth(st.loss)[2000:], 0.5); hi = np.nanpercentile(smooth(st.loss)[300:], 99)
            vmin = val.val_loss.min(); ax.set_ylim(min(lo, vmin) - 0.02, max(hi, val.val_loss.max()) + 0.02)
            ax.set_title(f'{c} · {"CPT" if a == "CPT" else "Scratch"}', fontsize=11); ax.grid(alpha=.3)
            if j == 0: ax.set_ylabel('masked recon loss')
            if i == 0 and j == 1: ax.legend(fontsize=7.5, loc='upper right')
            # ---- diagnostics on the full 16k trajectory
            full = branch_curve(st, br[16000], 16000)
            s = smooth(full.loss.to_numpy(), 500)
            post = full[full.step >= 500]
            med = pd.Series(full.loss).rolling(201, center=True, min_periods=50).median()
            spikes = int(((full.loss > 1.5 * med) & (full.step >= 500)).sum())
            ls = st.loss.to_numpy()
            rel_imp_last = (np.mean(ls[-3600:-1800]) - np.mean(ls[-1800:])) / np.mean(ls[-3600:-1800]) * 100
            rows.append({'corpus': c, 'arm': 'CPT' if a == 'CPT' else 'Scratch', 'nan_or_inf': int((~np.isfinite(full.loss)).sum()),
                         'train_loss_first100': full.loss[:100].mean(), 'train_loss_trunk_last1000': ls[-1000:].mean(),
                         'train_loss_16k_last200': full.loss.iloc[-200:].mean(),
                         'trunk_rel_drop_last_1800_steps_%': rel_imp_last,
                         'max_smoothed_rise_after_2k': float(np.nanmax(s[2000:] - np.fmin.accumulate(np.nan_to_num(s[2000:], nan=np.inf)))),
                         'spikes_>1.5x_rolling_median': spikes,
                         'clip_frac_after_warmup': post.clipped.mean(), 'grad_norm_median_last1000': full.grad_norm.iloc[-1000:].median(),
                         'grad_norm_max_after_warmup': post.grad_norm.max(),
                         'rmbval_1k/2k/4k/8k/16k': ' / '.join(f'{val[val.phase == f"decay_N{N:06d}"].val_loss.iloc[0]:.4f}' for N in BUD),
                         'rmbval_monotone_in_budget': bool(np.all(np.diff([val[val.phase == f"decay_N{N:06d}"].val_loss.iloc[0] for N in BUD]) < 0)),
                         'rmb_val_16k': rmb[16000]['pooled_all_val']})
            for N in BUD:
                vrows.append({'corpus': c, 'arm': 'CPT' if a == 'CPT' else 'Scratch', 'N': N, 'rmb_val_trainpy': val[val.phase == f'decay_N{N:06d}'].val_loss.iloc[0],
                              'rmb_val_pooled': rmb[N]['pooled_all_val'], 'rmb_val_mean3': rmb[N]['primary_mean3'],
                              'rmb_val_R': rmb[N]['loss_R'], 'rmb_val_M': rmb[N]['loss_M'], 'rmb_val_B': rmb[N]['loss_B']})
    for ax in axes[-1]: ax.set_xlabel('step')
    fig.suptitle(f'Training loss ({W}-step mean) · grey = shared stable trunk, colours = decay branches per budget; dots = common R+M+B val at branch end', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .985)); fig.savefig(OUT / 'curves_by_condition.png', dpi=110); plt.close(fig)

    # 16k trajectories of all 14 on one plane (own-corpus losses differ in level -> also normalised to step-1000 value)
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
    cm = plt.get_cmap('tab10')
    for k, c in enumerate(CORP):
        for a, ls_ in (('CPT', '-'), ('SCR', '--')):
            st, br, val, rmb = data[(c, a)]; full = branch_curve(st, br[16000], 16000); s = smooth(full.loss.to_numpy(), 300)
            lab = f'{c} {"CPT" if a == "CPT" else "Scratch"}'
            axs[0].plot(full.step, s, ls_, color=cm(k), lw=1.2, label=lab)
            axs[1].plot(full.step, s / np.nanmean(full.loss[900:1100]), ls_, color=cm(k), lw=1.2, label=lab)
    axs[0].set_ylim(0.2, 1.0); axs[0].set_title('16k trajectory, own-corpus train loss (300-step mean)'); axs[1].set_title('same, normalised to loss at step ~1k')
    axs[1].set_ylim(0.75, 1.1)
    for ax in axs: ax.axvline(14400, color='k', lw=.6, ls=':'); ax.grid(alpha=.3); ax.set_xlabel('step')
    axs[1].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(OUT / 'curves_budget16k_overlay.png', dpi=110); plt.close(fig)

    V = pd.DataFrame(vrows); V.to_csv(OUT / 'val_by_budget.csv', index=False)
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8))
    for k, c in enumerate(CORP):
        for a, ls_ in (('CPT', '-o'), ('Scratch', '--s')):
            x = V[(V.corpus == c) & (V.arm == a)]
            for ax, col in zip(axs, ('rmb_val_pooled', 'rmb_val_R', 'rmb_val_M', 'rmb_val_B')):
                ax.plot(x.N, x[col], ls_, color=cm(k), ms=4, label=f'{c} {a}')
    for ax, t in zip(axs, ('common val, pooled R+M+B', 'common val: R part', 'common val: M part', 'common val: B part')):
        ax.set_xscale('log', base=2); ax.set_xticks(BUD); ax.set_xticklabels(['1k', '2k', '4k', '8k', '16k']); ax.set_title(t); ax.grid(alpha=.3); ax.set_xlabel('budget (steps)')
    axs[0].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(OUT / 'val_vs_budget.png', dpi=110); plt.close(fig)

    S = pd.DataFrame(rows); S.to_csv(OUT / 'convergence_summary.csv', index=False)
    pd.set_option('display.width', 300); print(S.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
