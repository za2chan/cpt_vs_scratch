#!/usr/bin/env python3
"""Build fragile-reselect deliverables (local only; reads NFS, writes under OUT).
  fragile_reselect_all.csv, corrected copies of group summary tables, z-score impact tables."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

W = Path('/workspace/jaechan_lee/fragile_reselect')
REPO = Path('/workspace/jaechan_lee_local/git/cpt_vs_scratch')
OUT = REPO / 'results/fragile_reselect'
OUT.mkdir(parents=True, exist_ok=True)
MNT = Path('/mnt/workspace/jaechan_lee')
PRJ = MNT / 'project'
SHARDS = ['repro', 'coal_shardA', 'coal_shardB', 'hydraulic']
HEAD_SEEDS = [42, 43, 44, 45, 46]

targets = json.loads((W / 'targets.json').read_text())
new = {}
for sh in SHARDS:
    for f in (W / 'results' / sh).glob('*/*/summary.json'):
        s = json.loads(f.read_text())
        new[(s['label'], s['task'])] = s
miss = [(t['label'], t['task']) for t in targets if (t['label'], t['task']) not in new]
if miss:
    sys.exit(f'missing results: {miss}')


def old_per_seed(t):
    m = 'macro_f1' if t['task'] in ('hydraulic_system', 'tep', 'sk_chemical') else 'mse'
    base = MNT / t['path']
    vals = {}
    for f in sorted(base.glob(f'seed_*/{t["task"]}/results.json')):
        vals[int(f.parent.parent.name.split('_')[1])] = json.loads(f.read_text())[m]
    return m, vals


# ---------------------------------------------------------------- 1. per-encoder table
rows = []
for t in targets:
    s = new[(t['label'], t['task'])]
    m, ov = old_per_seed(t)
    nv = {r['seed']: r[m] for r in s['test_per_seed']}
    ovl = list(ov.values()); nvl = list(nv.values())
    sel_ep = s['selected_best_epochs']
    rows.append(dict(
        group=t['group'], label=t['label'], size=t['size'], task=t['task'], metric=m, checkpoint=t['checkpoint'],
        old_lr=t['old_lr'], old_bs=t['old_bs'], old_best_epoch=t['old_best_epoch'],
        old_n_head_seeds=len(ovl), old_mean=float(np.mean(ovl)), old_sd=float(np.std(ovl, ddof=1)),
        new_lr=s['selected_lr'], new_bs=s['selected_batch_size'], new_val_mean=s['selected_val_mean'],
        new_best_epochs_tune=';'.join(str(e) for e in sel_ep),
        new_n_head_seeds=len(nvl), new_mean=float(np.mean(nvl)), new_sd=float(np.std(nvl, ddof=1)),
        delta_new_minus_old=float(np.mean(nvl) - np.mean(ovl)),
        seed42_rule_lr=(s['single_seed42_choice'] or {}).get('lr'),
        seed42_rule_bs=(s['single_seed42_choice'] or {}).get('batch_size'),
        seed42_rule_best_epoch=(s['single_seed42_choice'] or {}).get('best_epoch'),
        seed42_rule_matches_old=((s['single_seed42_choice'] or {}).get('lr') == t['old_lr'] and
                                 (s['single_seed42_choice'] or {}).get('batch_size') == t['old_bs']),
        minutes=round(s['minutes'], 1), note=t.get('note', '')))
per = pd.DataFrame(rows)
per.to_csv(OUT / 'fragile_reselect_all.csv', index=False)
NEW = {(r['label'], r['task']): r for r in rows}
NEWSEED = {(t['label'], t['task']): {r['seed']: r[NEW[(t['label'], t['task'])]['metric']]
                                      for r in new[(t['label'], t['task'])]['test_per_seed']} for t in targets}

# ---------------------------------------------------------------- 2. corrected summary tables (new files)
def tci(vals):
    n = len(vals); m = float(np.mean(vals)); sd = float(np.std(vals, ddof=1)); h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return m, sd, m - h, m + h

changed_log = []
# 2a unified per-checkpoint tables
for fn in ['rq1_large_per_checkpoint_7tasks.csv', 'rq2_large_per_checkpoint_7tasks.csv']:
    df = pd.read_csv(REPO / 'results/unified' / fn)
    df['reselected'] = False
    for i, r in df.iterrows():
        k = (r['label'], r['task'])
        if k in NEW:
            changed_log.append((fn, k, r['mean'], NEW[k]['new_mean']))
            df.at[i, 'mean'] = NEW[k]['new_mean']; df.at[i, 'sd'] = NEW[k]['new_sd']
            df.at[i, 'n_eval_units'] = NEW[k]['new_n_head_seeds']; df.at[i, 'reselected'] = True
    df.to_csv(OUT / fn.replace('.csv', '_fragile_reselected.csv'), index=False)
# 2b v3_scaling summary
df = pd.read_csv(REPO / 'results/v3_scaling/summary.csv')
df['reselected'] = False
for i, r in df.iterrows():
    k = (r['label'], r['task'])
    if k in NEW:
        m, sd, lo, hi = tci(list(NEWSEED[k].values()))
        changed_log.append(('v3_scaling/summary.csv', k, r['mean'], m))
        df.loc[i, ['n', 'mean', 'sd', 'ci95_lo', 'ci95_hi', 'reselected']] = [len(NEWSEED[k]), m, sd, lo, hi, True]
df.to_csv(OUT / 'v3_scaling_summary_fragile_reselected.csv', index=False)

# 2c comparison_vs_vanilla (paired by head seed, t 95% CI, verdict by CI sign) — verify old row is reproduced first
VAN = PRJ / 'final_retrain_v3_eval/results/comparison_vs_vanilla.csv'
cmp = pd.read_csv(VAN)
def seedvals(label, task, metric):
    base = PRJ / 'final_retrain_v3_eval/results/eval_tuned' / label
    return {s: json.loads((base / f'seed_{s}' / task / 'results.json').read_text())[metric] for s in HEAD_SEEDS}
def compare_row(van, v3, direction):
    d = np.array([v3[s] - van[s] for s in HEAD_SEEDS])
    n = len(d); dm = float(d.mean()); dsd = float(d.std(ddof=1)); h = stats.t.ppf(0.975, n - 1) * dsd / math.sqrt(n)
    lo, hi = dm - h, dm + h
    sgn = 1 if direction == 'higher' else -1
    gain, glo, ghi = sgn * dm, min(sgn * lo, sgn * hi), max(sgn * lo, sgn * hi)
    vm = float(np.mean(list(van.values())))
    verdict = 'WIN' if glo > 0 else ('LOSS' if ghi < 0 else 'TIE/NS')
    return dict(vanilla_mean=vm, vanilla_sd=float(np.std(list(van.values()), ddof=1)),
                v3_mean=float(np.mean(list(v3.values()))), v3_sd=float(np.std(list(v3.values()), ddof=1)),
                delta_v3_minus_vanilla=dm, delta_sd=dsd, delta_ci95_lo=lo, delta_ci95_hi=hi,
                gain_mean=gain, gain_ci95_lo=glo, gain_ci95_hi=ghi, rel_gain_pct=gain / abs(vm) * 100, verdict_95ci=verdict)
ri = cmp.index[(cmp['size'] == 'large') & (cmp['task'] == 'coal_fired_boiler')][0]
old_chk = compare_row(seedvals('vanilla_large', 'coal_fired_boiler', 'mse'), seedvals('v3_large', 'coal_fired_boiler', 'mse'), 'lower')
for k in ('vanilla_mean', 'v3_mean', 'delta_sd', 'delta_ci95_lo', 'rel_gain_pct'):
    assert abs(old_chk[k] - cmp.at[ri, k]) < 1e-9, (k, old_chk[k], cmp.at[ri, k])
cmp_new = cmp.copy(); cmp_new['reselected'] = False
newrow = compare_row(NEWSEED[('vanilla_large', 'coal_fired_boiler')], NEWSEED[('v3_large', 'coal_fired_boiler')], 'lower')
for k, v in newrow.items():
    cmp_new.at[ri, k] = v
cmp_new.at[ri, 'reselected'] = True
cmp_new.to_csv(OUT / 'comparison_vs_vanilla_fragile_reselected.csv', index=False)
v3_verdict = dict(old={k: old_chk[k] for k in ('vanilla_mean', 'v3_mean', 'rel_gain_pct', 'gain_ci95_lo', 'gain_ci95_hi', 'verdict_95ci')},
                  new={k: newrow[k] for k in ('vanilla_mean', 'v3_mean', 'rel_gain_pct', 'gain_ci95_lo', 'gain_ci95_hi', 'verdict_95ci')})

# 2d layer_reuse pilot tables: raw coal value replaced, *_norm / mean_norm columns NOT recomputed (flagged)
LR = PRJ / 'cpt_vs_scratch/layer_reuse_pilot/results'
k = ('P1_reuse_embed_s0_N128000', 'coal_fired_boiler')
for fn in ['layer_reuse_pilot_N128000.csv', 'layer_reuse_pilot.csv']:
    df = pd.read_csv(LR / fn)
    df['reselected_note'] = ''
    hit = df['label'].astype(str).str.contains('P1') & df['label'].astype(str).str.contains('N128000') if 'label' in df else []
    for i in df.index[hit]:
        changed_log.append((f'layer_reuse/{fn}', (df.at[i, 'label'], 'coal_fired_boiler'), df.at[i, 'coal_fired_boiler'], NEW[k]['new_mean']))
        df.at[i, 'coal_fired_boiler'] = NEW[k]['new_mean']
        df.at[i, 'reselected_note'] = 'coal raw replaced (5 head seeds, multi-seed reselect); *_norm and mean_norm_* NOT recomputed'
    df.to_csv(OUT / fn.replace('.csv', '_fragile_reselected.csv'), index=False)
pd.DataFrame(changed_log, columns=['table', 'key', 'old', 'new']).to_csv(OUT / 'corrected_tables_changes.csv', index=False)

# ---------------------------------------------------------------- 3. z-scores (load_small_reference formula)
SMALL = pd.read_csv(MNT / 'cpt_vs_scratch/results/unified/rq1_small_7tasks_3seed_summary.csv')
TASKS_6 = [('tep', 'tep', +1), ('hydraulic_system', 'hydraulic_system', +1), ('turning_chatter', 'turning_chatter_fw', +1),
           ('samyang', 'samyang', -1), ('coal_fired_boiler', 'coal_fired_boiler', -1), ('mcmaster', 'mcmaster_soc', -1)]
def small_ref(van_df):
    vl = van_df[van_df['size'] == 'large'].set_index('task')['vanilla_mean'].to_dict()
    ref = {}
    for lkey, skey, sgn in TASKS_6:
        sub = SMALL[SMALL['task'] == skey].set_index('N')
        sd = float(np.sqrt(np.mean(np.concatenate([sub['A1_sd'].values ** 2, sub['A2_sd'].values ** 2]))))
        r0 = sub.loc[2000]; a0 = float(r0['A1_mean'] - sgn * r0['A1_vs_A0'])
        ref[lkey] = dict(sgn=sgn, a0_small=a0, sd_small=sd, a0_large=float(vl[lkey]),
                         z_large_a0=float(sgn * (vl[lkey] - a0) / sd))
    return ref
ref_old, ref_new = small_ref(cmp), small_ref(cmp_new)
pub = dict(old=float(np.mean([ref_old[k]['z_large_a0'] for k in ref_old])), new=float(np.mean([ref_new[k]['z_large_a0'] for k in ref_new])),
           coal_old=ref_old['coal_fired_boiler']['z_large_a0'], coal_new=ref_new['coal_fired_boiler']['z_large_a0'])

zrows = []
for fn, pref in [('rq1_large_per_checkpoint_7tasks.csv', ('large_cpt_lr1e-5_s0_', 'large_cpt_lr3e-4_s0_')),
                 ('rq2_large_per_checkpoint_7tasks.csv', ('large_rq2_B_cpt_lr3e-4_s0_', 'large_rq2_M_cpt_lr3e-4_s0_'))]:
    old = pd.read_csv(REPO / 'results/unified' / fn).drop_duplicates(['label', 'task'])
    newt = pd.read_csv(OUT / fn.replace('.csv', '_fragile_reselected.csv')).drop_duplicates(['label', 'task'])
    for lab in sorted(old['label'].unique(), key=lambda x: (x.rsplit('_N', 1)[0], int(x.rsplit('_N', 1)[-1]) if x.rsplit('_N', 1)[-1].isdigit() else 0)):
        if not lab.startswith(pref):
            continue
        rec = {'table': fn, 'label': lab}
        for tag, df in (('old', old), ('new', newt)):
            v = df[df['label'] == lab].set_index('task')['mean'].to_dict()
            zs = {}
            for lkey, _, sgn in TASKS_6:
                if lkey in v:
                    r = ref_old[lkey] if tag == 'old' else ref_new[lkey]
                    zs[lkey] = sgn * (v[lkey] - r['a0_small']) / r['sd_small']
            rec[f'coal_z_{tag}'] = zs.get('coal_fired_boiler', np.nan)
            rec[f'hydraulic_z_{tag}'] = zs.get('hydraulic_system', np.nan)
            rec[f'pooled6_z_{tag}'] = float(np.mean(list(zs.values()))) if len(zs) == 6 else np.nan
        rec['reselected'] = any((lab, t) in NEW for t in ('coal_fired_boiler', 'hydraulic_system'))
        zrows.append(rec)
z = pd.DataFrame(zrows)
z.to_csv(OUT / 'z_impact_large_curves.csv', index=False)
json.dump(dict(public_large_a0_pooled_z=pub, v3_vs_vanilla_large_coal=v3_verdict,
               small_reference={k: {kk: vv for kk, vv in v.items()} for k, v in ref_new.items()}),
          open(OUT / 'conclusions.json', 'w'), indent=1, default=float)
print(per[['label', 'task', 'old_lr', 'old_bs', 'old_mean', 'old_sd', 'new_lr', 'new_bs', 'new_mean', 'new_sd', 'seed42_rule_lr', 'seed42_rule_bs']].to_string())
print(json.dumps(dict(pub=pub, v3=v3_verdict), indent=1, default=float))
print(z.to_string())
