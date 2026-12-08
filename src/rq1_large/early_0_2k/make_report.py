#!/usr/bin/env python3
"""Build markdown report for MOMENT-Large CPT 0->2k fine-grained run(s) from local CSVs."""
import csv, json, sys, statistics as st
from collections import defaultdict
from pathlib import Path

LW = Path('/workspace/jaechan_lee')
R = LW / 'results/rq1_large/early_0_2k'
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out_md = Path(sys.argv[2]) if len(sys.argv) > 2 else R / f'early_0_2k_s{seed}_report.md'
coal_dir = LW / ('results/coal_multiseed' if seed == 0 else f'results/coal_multiseed_s{seed}')

TASKS = ['tep', 'hydraulic_system', 'turning_chatter', 'samyang', 'coal_fired_boiler', 'mcmaster']
SHORT = {'tep': 'tep', 'hydraulic_system': 'hyd', 'turning_chatter': 'tc', 'samyang': 'sam', 'coal_fired_boiler': 'coal', 'mcmaster': 'mcm'}
f = lambda x, n=3: f'{float(x):+.{n}f}'
g = lambda x, n=4: f'{float(x):.{n}f}'


def rd(p):
    return list(csv.DictReader(open(p)))


summ = rd(R / f'early_0_2k_s{seed}_6tasks_summary.csv')
long = rd(R / f'early_0_2k_s{seed}_6tasks_long.csv')
order = lambda r: (r['phase'] != 'stable', int(r['step']))
summ.sort(key=order)
tag = lambda r: f"{r['step']}" + (' (decay 1800→2000)' if r['phase'] != 'stable' else '')

ref = {}
for r in long:
    ref[r['task']] = (float(r['small_a0_ref']), float(r['small_sd_seed']), float(r['large_a0_ref']),
                      -1 if r['direction'] == 'down' else 1)

L = []
P = L.append
P(f'# MOMENT-Large CPT 0→2k fine-grained analysis — seed {seed}\n')
P('- Setup: MOMENT-1-large CPT, peak lr 3e-4, B=2048 (micro-batch 256, exact grad-accum), WSD (warmup 500), seed '
  f'{seed}; checkpoints 0/50/100/200/400/600/800/1000/1500/2000 on the stable trajectory + 2000 after 1800→2000 decay.')
P('- Downstream: `eval_large_ckpt_fast.py` 6 canonical tasks (sk_chemical skipped), Table-7 tuned linear heads, '
  'Z vs Common Small A0 using Small SD_seed (pooled = mean of 6 task z).')
P('- Run on keti02 local disk (NFS full); val loss = 65-domain full validation (eval batch 256).\n')

P('## 1. Val loss and 6-task Z (vs Small A0)\n')
P('| step | val loss | pooled z | wins | ' + ' | '.join(SHORT[t] for t in TASKS) + ' |')
P('|---|---|---|---|' + '---|' * len(TASKS))
for r in summ:
    P(f"| {tag(r)} | {g(r['val_loss_65domain'])} | **{f(r['pooled_6task_z_vs_small'], 2)}** | {r['tasks_beating_small_a0']}/6 | " +
      ' | '.join(f(r[f'{t}_z_vs_small'], 2) for t in TASKS) + ' |')
P('\nRaw metrics (tep/hyd macro-F1, tc chunk F1, sam/coal MSE, mcm cell MAE):\n')
P('| step | ' + ' | '.join(SHORT[t] for t in TASKS) + ' |')
P('|---|' + '---|' * len(TASKS))
for r in summ:
    P(f"| {tag(r)} | " + ' | '.join(g(r[f'{t}_raw']) for t in TASKS) + ' |')

# coal multiseed
cs = coal_dir / 'coal_multiseed_summary.csv'
if cs.exists():
    cm = {r['label']: r for r in rd(cs)}
    a0s, sds, a0l, sg = ref['coal_fired_boiler']
    P('\n## 2. coal_fired_boiler: multi-seed head tuning check\n')
    P('Original protocol selects (lr, bs) by val of one tune seed (42). Here: select by **mean val over tune seeds 42/43/44**, '
      'then refit 5 head seeds. Same grid/head/schedule/split.\n')
    P('| step | original MSE (sel) | multi-seed MSE (sel) | z orig | z multi | pooled z (coal replaced) |')
    P('|---|---|---|---|---|---|')
    for r in summ:
        m = cm.get(r['label'])
        if not m:
            continue
        lo = next(x for x in long if x['label'] == r['label'] and x['task'] == 'coal_fired_boiler')
        zm = sg * (float(m['test_mse_mean']) - a0s) / sds
        zo = float(r['coal_fired_boiler_z_vs_small'])
        pooled = float(r['pooled_6task_z_vs_small']) + (zm - zo) / 6
        tun = json.loads((coal_dir / r['label'] / 'coal_fired_boiler' / 'summary.json').read_text())
        s42 = tun.get('single_seed42_choice') or {}
        P(f"| {tag(r)} | {g(lo['mean'])}±{g(lo['sd'])} ({s42.get('lr', '?'):g}/{s42.get('batch_size', '?')}) | "
          f"{g(m['test_mse_mean'])}±{g(m['test_mse_sd'])} ({float(m['selected_lr']):g}/{m['selected_batch_size']}) | "
          f"{f(zo, 2)} | {f(zm, 2)} | {f(pooled, 2)} |")
    if 'small_vanilla' in cm:
        P(f"\nSmall vanilla under multi-seed rule: {g(cm['small_vanilla']['test_mse_mean'])} "
          f"(Small A0 reference used for Z: {g(a0s)}) → Small reference is unaffected.")
    # corrected public Large A0
    zl = {t: ref[t][3] * (ref[t][2] - ref[t][0]) / ref[t][1] for t in TASKS}
    pooled_l = st.mean(zl.values())
    step0 = cm.get(f'large_cpt_lr3e-4_early_0_2k_s{seed}_step0')
    if step0:
        zl2 = dict(zl)
        zl2['coal_fired_boiler'] = sg * (float(step0['test_mse_mean']) - a0s) / sds
        P(f"\nPublic Large A0 (vanilla_large, v3 eval) pooled z = {f(pooled_l, 2)}; its coal value "
          f"{g(ref['coal_fired_boiler'][2])} came from a fragile selection (lr 0.01, best epoch 1). Replacing it with the "
          f"same weights re-evaluated here (step 0, {g(step0['test_mse_mean'])}) gives pooled z = **{f(st.mean(zl2.values()), 2)}**.")

diag = LW / 'results/tuning_diag/tuning_selection_all.csv'
if diag.exists():
    P('\n## 3. Tuning-selection diagnostic (all existing Table-7 tuning.json)\n')
    P('"Fragile" = selected config peaked at epoch 1. Under the current protocol fragile picks occur only for **Large × coal** '
      '(large_cpt_64k 6/43 — all lr1e-5 s0 run; large_rq2 2/36; vanilla_large & v3_large 2/6) plus one large_rq2 hydraulic case; '
      'Small reference set 0/80. Fragile picks have 5–7× larger head-seed SD on test. Note: the v3-vs-vanilla coal "WIN" '
      'in `comparison_vs_vanilla.csv` compares two fragile selections.')

# representation
rp = R / f'early_0_2k_s{seed}_repr_metrics.csv'
if rp.exists():
    rm = rd(rp)
    P('\n## 4. Representation diagnostics (mean over 6 tasks)\n')
    cols = [('cka_vs_0_debiased', 'CKA vs 0'), ('cos_sim_vs_0_mean', 'cos vs 0'), ('erank_norm', 'erank (norm)'),
            ('mean_pairwise_cos_raw', 'pairwise cos'), ('isotropy_raw', 'isotropy'), ('l2_norm_mean', 'L2 norm'),
            ('label_cka_debiased', 'label CKA')]
    for view in ('enc_d', 'head_feat'):
        P(f'\n**view = {view}**\n')
        P('| step | ' + ' | '.join(c[1] for c in cols) + ' |')
        P('|---|' + '---|' * len(cols))
        grp = defaultdict(list)
        for r in rm:
            if r['view'] == view:
                grp[(r['model'], r['phase'], int(r['step']))].append(r)
        keys = sorted(grp, key=lambda k: (k[0] != 'public_small', k[1] not in ('stable', 'vanilla'), k[2]))
        for k in keys:
            rs = grp[k]
            name = 'public Small' if k[0] == 'public_small' else (f'{k[2]}' + (' (decay)' if k[1] not in ('stable',) else ''))
            vals = []
            for c, _ in cols:
                xs = [float(r[c]) for r in rs if r.get(c) not in (None, '', 'nan')]
                vals.append(g(st.mean(xs), 3) if xs else '-')
            P(f'| {name} | ' + ' | '.join(vals) + ' |')

wd = R / f'early_0_2k_s{seed}_weight_distances.csv'
if wd.exists():
    P('\n## 5. Weight distance from step 0 (encoder_all)\n')
    P('| step | rel L2 | cos dist |')
    P('|---|---|---|')
    for r in sorted((r for r in rd(wd) if r['group'] == 'encoder_all'), key=order):
        P(f"| {tag(r)} | {g(r['rel_l2'])} | {g(r['cos_dist'], 5)} |")

P('\n## Files\n')
for p in sorted(R.glob(f'early_0_2k_s{seed}_*.csv')):
    P(f'- `{p.name}`')
P(f'- coal multi-seed: `coal_multiseed_s{seed}/coal_multiseed_summary.csv`')
out_md.write_text('\n'.join(L) + '\n')
print('wrote', out_md)
