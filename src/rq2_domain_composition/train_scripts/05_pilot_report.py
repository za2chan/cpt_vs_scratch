#!/usr/bin/env python3
"""Stage 5 — summarize the 4k LR pilot (after cpt_vs_scratch/train/pilot_report.py).

Per run: val_R/M/B loss of model_N004000 and their equal-weight mean (primary), per-dataset loss,
pre-clip grad-norm p50/p90/p99 and clip rate for warmup [0,500) and after warmup [500,4000),
failure step + last finite loss/grad norm if a run stopped, resume states and model paths.
Cross-run checks: identical window/mask hashes at every step for all runs; identical step-0
weights for the two LRs of the same arm.
Writes results/pilot4k_summary.json and results/pilot4k_table.md.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
PILOT = HERE/'runs'/'pilot4k'
LOG = HERE/'logs'
INIT = {'A1': 'CPT', 'A2': 'Scratch'}


def jsonl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l] if p.exists() else []


def gstats(recs):
    if not recs:
        return None
    g = np.array([r['grad_norm'] for r in recs]); c = np.array([r['clipped'] for r in recs])
    return {'steps': len(recs), 'gn_p50': float(np.median(g)), 'gn_p90': float(np.percentile(g, 90)),
            'gn_p99': float(np.percentile(g, 99)), 'gn_max': float(g.max()), 'clip_rate': float(c.mean())}


def failure_info(run):
    """Look for a FloatingPointError in the driver logs for this run."""
    for lf in sorted(LOG.glob('pilot4k*.log')):
        txt = lf.read_text(errors='replace')
        if f'FAILED' in txt and run.name in txt:
            m = re.findall(r'non-finite (loss|gradient norm) at step (\d+)', txt)
            return {'log': str(lf), 'reason': m[-1][0] if m else 'see log', 'step': int(m[-1][1]) if m else None}
    return None


def main():
    rows, hashes, init_w = [], {}, {}
    for run in sorted(PILOT.glob('*_s0_lr*')):
        ident = json.loads((run/'run.json').read_text())['identity']
        st = jsonl(run/'logs'/'steps_stable.jsonl'); dc = jsonl(run/'logs'/'steps_decay_N004000.jsonl')
        steps = st + dc
        hashes[run.name] = [(r['step'], r['idx'], r['mask']) for r in steps]
        val = next(iter(sorted((run/'logs').glob('val_rmb_model_N004000.json'))), None)
        v = json.loads(val.read_text()) if val else {}
        fail = None
        model = run/'models'/'model_N004000.pth'
        if not model.exists():
            fail = failure_info(run) or {'reason': 'incomplete'}
            last = steps[-1] if steps else None
            fail.update({'last_logged_step': last['step'] if last else None,
                         'last_loss': last['loss'] if last else None, 'last_grad_norm': last['grad_norm'] if last else None})
        states = {s: str(run/'states'/f'step_{s:06d}.pt') for s in (900, 1800, 3600) if (run/'states'/f'step_{s:06d}.pt').exists()}
        m0 = run/'models'/'model_N000000.pth'
        if m0.exists():
            init_w[run.name] = (ident['arm'], torch.load(m0, map_location='cpu', weights_only=False)['model_state_dict'])
        vf = {(r['phase'], r['step']): r['val_loss'] for r in jsonl(run/'logs'/'val_full.jsonl')}
        rows.append({'run': run.name, 'init': INIT[ident['arm']], 'arm': ident['arm'], 'peak_lr': ident['peak_lr'],
                     'loss_R': v.get('loss_R'), 'loss_M': v.get('loss_M'), 'loss_B': v.get('loss_B'),
                     'mean3': v.get('primary_mean3'), 'pooled_all_val': v.get('pooled_all_val'),
                     'by_dataset': v.get('by_dataset'), 'by_val_kind': v.get('by_val_kind'),
                     'val_pooled_at_stable': {s: vf.get(('stable', s)) for s in (900, 1800, 3600)},
                     'warmup_0_500': gstats([r for r in steps if r['step'] < 500]),
                     'post_warmup_500_4000': gstats([r for r in steps if r['step'] >= 500]),
                     'decay_3600_4000': gstats(dc),
                     'loss_last100_train': float(np.mean([r['loss'] for r in steps[-100:]])) if steps else None,
                     'sec_per_step_median': float(np.median([r['sec'] for r in steps[50:]])) if len(steps) > 60 else None,
                     'resume_states': states, 'branch_state_3600': states.get(3600),
                     'model_4k': str(model) if model.exists() else None,
                     'status': 'done' if model.exists() and v else ('failed' if fail else 'incomplete'), 'failure': fail})
    # cross-run identity of batches and masks
    names = list(hashes)
    ref = hashes[names[0]] if names else []
    same_batches = {n: hashes[n] == ref for n in names}
    common = min((len(h) for h in hashes.values()), default=0)
    same_prefix = {n: hashes[n][:common] == ref[:common] for n in names}
    init_same = {}
    for arm in ('A1', 'A2'):
        ws = [(n, w) for n, (a, w) in init_w.items() if a == arm]
        if len(ws) >= 2:
            a0 = ws[0][1]
            init_same[arm] = all(all(torch.equal(a0[k], w[k]) for k in a0) for _, w in ws[1:])
    out = {'runs': rows, 'checks': {'identical_window_and_mask_hashes_all_steps': same_batches,
                                    'identical_hashes_over_common_steps': same_prefix, 'common_steps': common,
                                    'identical_step0_weights_within_arm': init_same}}
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results'/'pilot4k_summary.json').write_text(json.dumps(out, indent=1))
    f = lambda x: '-' if x is None else f'{x:.5f}'
    pct = lambda s: '-' if s is None else f"{100*s['clip_rate']:.2f}%"
    lines = ['| 초기화 | Peak LR | R loss | M loss | B loss | 3개 분야 평균 | warmup 이후 clip 비율 | 완료 상태 |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in sorted(rows, key=lambda r: (r['arm'], r['peak_lr'])):
        lines.append(f"| {r['init']} | {r['peak_lr']:g} | {f(r['loss_R'])} | {f(r['loss_M'])} | {f(r['loss_B'])} | "
                     f"{f(r['mean3'])} | {pct(r['post_warmup_500_4000'])} | {r['status']} |")
    (HERE/'results'/'pilot4k_table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(json.dumps(out['checks'], indent=1))
    for r in rows:
        w, p = r['warmup_0_500'], r['post_warmup_500_4000']
        if w and p:
            print(f"{r['run']}: warmup gn p50/p90/p99 {w['gn_p50']:.3f}/{w['gn_p90']:.3f}/{w['gn_p99']:.3f} clip {100*w['clip_rate']:.1f}% | "
                  f"post gn {p['gn_p50']:.3f}/{p['gn_p90']:.3f}/{p['gn_p99']:.3f} clip {100*p['clip_rate']:.2f}% max {p['gn_max']:.2f}")


if __name__ == '__main__':
    main()
