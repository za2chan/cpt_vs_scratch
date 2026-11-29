#!/usr/bin/env python3
"""Training/validation reconstruction-loss curves for A1 1e-3, A2 1e-3, A1 1e-4 (3 seeds), with the
step-0 validation loss of the public model (A0) and random init (R). Writes train_loss_curves.png."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train/runs/main')
HERE = Path(__file__).resolve().parent
S0 = json.loads((HERE/'val_step0.json').read_text())
CONDS = [('A1', '1e-3', 'A1 CPT 1e-3', '#D55E00'), ('A2', '1e-3', 'A2 scratch 1e-3', '#0072B2'), ('A1', '1e-4', 'A1 CPT 1e-4', '#E69F00')]
B = [2000, 4000, 8000, 16000, 32000, 64000]
INK, INK2, GRID = '#171a1f', '#4a515b', '#e3e7ec'


def train_loss(run):
    L = np.array([json.loads(l)['loss'] for l in open(run/'logs/steps_stable.jsonl')])
    return L


def smooth(x, w):
    c = np.cumsum(np.insert(x, 0, 0)); out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - w + 1); out[i] = (c[i+1] - c[lo]) / (i + 1 - lo)
    return out


def val(run):
    return {(r['phase'], r['step']): r['val_loss'] for r in map(json.loads, open(run/'logs/val_full.jsonl'))}


plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlelocation': 'left'})
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={'width_ratios': [1.25, 1, 1]})
summary = {}
for arm, lr, label, col in CONDS:
    curves = []
    for s in (0, 1, 2):
        L = train_loss(RUNS/f'{arm}_s{s}_lr{lr}')
        w = np.clip(np.arange(len(L)) // 20, 1, 500)            # widen the window as steps grow
        sm = np.array([L[max(0, i-w[i]+1):i+1].mean() for i in range(0, len(L))]) if False else None
        curves.append(L)
    n = min(len(c) for c in curves)
    m = np.mean([c[:n] for c in curves], 0)
    steps = np.arange(1, n+1)
    msm = smooth(m, 200)
    ax[0].plot(steps, msm, color=col, lw=2, label=label)
    if any(len(c) > n for c in curves):                          # seed-0 extension
        c0 = [c for c in curves if len(c) > n][0]
        ax[0].plot(np.arange(n, len(c0))+1, smooth(c0, 200)[n:], color=col, lw=1.4, ls=(0, (4, 2)))
    summary[label] = {'train@1': float(m[0]), 'train@100': float(msm[99]), 'train@2k': float(msm[1999]), 'train@57.6k': float(msm[-1])}
    # validation: stable checkpoints and budget models
    vs = [val(RUNS/f'{arm}_s{s}_lr{lr}') for s in (0, 1, 2)]
    vb = np.array([[v[(f'decay_N{b:06d}', b)] for b in B] for v in vs])
    ax[1].plot(B, vb.mean(0), color=col, lw=2, marker='o', ms=5, label=label, zorder=3)
    for k in range(3):
        ax[1].scatter(B, vb[k], color=col, s=10, alpha=.35, lw=0, zorder=2)
    ext = [(b, vs[0][(f'decay_N{b:06d}', b)]) for b in (76700, 96000) if (f'decay_N{b:06d}', b) in vs[0]]
    if ext:
        ax[1].plot([64000] + [e[0] for e in ext], [vb[0][-1]] + [e[1] for e in ext], color=col, lw=1.4, ls=(0, (4, 2)), marker='D', ms=4.5)
    summary[label]['val'] = [round(float(x), 4) for x in vb.mean(0)]; summary[label]['val_ext_s0'] = ext
# A2 - A1 validation gap per seed
vA1 = np.array([[val(RUNS/f'A1_s{s}_lr1e-3')[(f'decay_N{b:06d}', b)] for b in B] for s in (0, 1, 2)])
vA2 = np.array([[val(RUNS/f'A2_s{s}_lr1e-3')[(f'decay_N{b:06d}', b)] for b in B] for s in (0, 1, 2)])
vA1b = np.array([[val(RUNS/f'A1_s{s}_lr1e-4')[(f'decay_N{b:06d}', b)] for b in B] for s in (0, 1, 2)])
for d, label, col in [(vA2 - vA1, 'A2 - A1 1e-3', '#D55E00'), (vA2 - vA1b, 'A2 - A1 1e-4', '#E69F00')]:
    ax[2].plot(B, d.mean(0), color=col, lw=2, marker='o', ms=5, label=label, zorder=3)
    for k in range(3):
        ax[2].scatter(B, d[k], color=col, s=10, alpha=.35, lw=0, zorder=2)
    summary[label] = [round(float(x), 4) for x in d.mean(0)]
# seed 0 only: 64k -> 76.7k -> 96k
EXT = [64000, 76700, 96000]
s0 = {k: val(RUNS/k) for k in ('A1_s0_lr1e-3', 'A2_s0_lr1e-3', 'A1_s0_lr1e-4')}
g = lambda k: [s0[k][(f'decay_N{b:06d}', b)] for b in EXT]
for d, col in [(np.subtract(g('A2_s0_lr1e-3'), g('A1_s0_lr1e-3')), '#D55E00'), (np.subtract(g('A2_s0_lr1e-3'), g('A1_s0_lr1e-4')), '#E69F00')]:
    ax[2].plot(EXT, d, color=col, lw=1.4, ls=(0, (4, 2)), marker='D', ms=4.5, zorder=3)
summary['seed0_gap_64k_76.7k_96k'] = {'A2-A1 1e-3': [round(float(x), 4) for x in np.subtract(g('A2_s0_lr1e-3'), g('A1_s0_lr1e-3'))],
                                      'A2-A1 1e-4': [round(float(x), 4) for x in np.subtract(g('A2_s0_lr1e-3'), g('A1_s0_lr1e-4'))]}
ax[2].plot([], [], color=INK2, lw=1.4, ls=(0, (4, 2)), marker='D', ms=4.5, label='seed 0 only: 64k-96k')
ax[2].axhline(0, color='#9aa3ae', lw=1.2)

a0 = S0['A0']['val_full']; r = np.mean([S0[f'R_s{s}']['val_full'] for s in range(3)])
ax[0].set(xscale='log', ylim=(0.32, 0.62), xlim=(10, 9e4), xlabel='training step (log)', ylabel='train loss (masked MSE, dropout on)')
ax[0].set_title('(a) Train loss (3-seed mean, 200-step avg)')
ax[0].annotate(f'step 1: A1 {summary["A1 CPT 1e-3"]["train@1"]:.2f}, A2 {summary["A2 scratch 1e-3"]["train@1"]:.2f}\n(above the axis)', xy=(12, 0.615), va='top', fontsize=9, color=INK2)
ax[0].text(0.98, 0.70, 'dashed (right end): seed 0 only,\nstable 57.6k to 86.4k', transform=ax[0].transAxes, fontsize=8.5, color=INK2, ha='right')
ax[1].set(xscale='log', xticks=B + [96000], xticklabels=['2k', '4k', '8k', '16k', '32k', '64k', '96k'], xlabel='budget N (log)', ylabel='full val loss (eval mode)')
ax[1].set_title('(b) Validation loss of the budget-N models')
ax[1].text(2100, ax[1].get_ylim()[1] if False else 0.0, '')
ax[1].text(0.98, 0.97, f'step 0 (off the axis)\nA0 public weights {a0:.3f}\nR random init {r:.2f} (3 seeds)', transform=ax[1].transAxes, ha='right', va='top', fontsize=9, color=INK2)
ax[1].plot([], [], color=INK2, lw=1.4, ls=(0, (4, 2)), marker='D', ms=4.5, label='seed 0 only: 76.7k, 96k')
ax[2].set(xscale='log', xticks=B + [96000], xticklabels=['2k', '4k', '8k', '16k', '32k', '64k', '96k'], xlabel='budget N (log)', ylabel='val loss gap (+ = A1 lower)')
ax[2].set_title('(c) A2 minus A1 val loss (dots: per seed)')
for a in ax:
    a.grid(True, color=GRID, lw=.8); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False)
    a.minorticks_off()
ax[0].legend(frameon=False, loc='upper right'); ax[1].legend(frameon=False, loc='lower left', fontsize=9); ax[2].legend(frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(HERE/'train_loss_curves.png', dpi=150)
print(json.dumps(summary, indent=1, ensure_ascii=False))
