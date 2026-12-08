#!/usr/bin/env python3
"""Evaluate MOMENT-1-Large 0->2k fine-grained CPT checkpoints on 6 canonical tasks
and compute Common Small-referenced 6-Task Pooled Z-scores.

Uses eval_large_ckpt_fast.py (skipping sk_chemical) with full resume safety and
strict isolation under <run_dir>/eval_results.
"""
import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', '/mnt/workspace/jaechan_lee/.cache/huggingface')

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRJ = Path('/mnt/workspace/jaechan_lee/project')
sys.path.insert(0, str(HERE))

import eval_large_ckpt_fast as FAST_EVAL  # noqa: E402

KST = timezone(timedelta(hours=9))
DEFAULT_STEPS = [0, 50, 100, 200, 400, 600, 800, 1000, 1500, 2000]

SMALL_7TASK_CSV = Path('/mnt/workspace/jaechan_lee/cpt_vs_scratch/results/unified/rq1_small_7tasks_3seed_summary.csv')
VAN_CSV = PRJ / 'final_retrain_v3_eval/results/comparison_vs_vanilla.csv'

# (eval_key, small_summary_key, display_name, metric_name, direction, sign, n_eval_units, protocol)
TASKS_6 = [
    ('tep',               'tep',                'TEP',               'macro_f1',       'up',   +1, 5,  'table7_linear_5seeds'),
    ('hydraulic_system',  'hydraulic_system',   'Hydraulic System',  'macro_f1',       'up',   +1, 5,  'table7_linear_5seeds'),
    ('turning_chatter',   'turning_chatter_fw', 'Turning Chatter',   'chunk_fw',       'up',   +1, 10, 'turning_chatter_q2'),
    ('samyang',           'samyang',            'Samyang',           'mse',            'down', -1, 5,  'table7_linear_5seeds'),
    ('coal_fired_boiler', 'coal_fired_boiler',  'Coal-Fired Boiler', 'mse',            'down', -1, 5,  'table7_linear_5seeds'),
    ('mcmaster',          'mcmaster_soc',       'McMaster Battery',  'cell_macro_mae', 'down', -1, 3,  'mcmaster_loco_ridge'),
]


def load_small_reference():
    """Load exact Common Small A0 baseline and Small SD_seed scale for the 6 canonical tasks."""
    sdf = pd.read_csv(SMALL_7TASK_CSV)
    van_df = pd.read_csv(VAN_CSV)
    van_l_raw = van_df[van_df['size'] == 'large'].set_index('task')['vanilla_mean'].to_dict()

    ref = {}
    for lkey, skey, disp, metric, direction, sgn, _, _ in TASKS_6:
        sub = sdf[sdf['task'] == skey].set_index('N')
        vars_all = np.concatenate([sub['A1_sd'].values ** 2, sub['A2_sd'].values ** 2])
        sd_small = float(np.sqrt(np.mean(vars_all)))
        r0 = sub.loc[2000]
        a0_small = float(r0['A1_mean'] - sgn * r0['A1_vs_A0'])
        a0_large = float(van_l_raw[lkey])
        ref[lkey] = {
            'small_key': skey,
            'display': disp,
            'metric': metric,
            'direction': direction,
            'sign': sgn,
            'a0_small': a0_small,
            'a0_large': a0_large,
            'sd_small': sd_small,
            'z_large_a0_vs_small_a0': float(sgn * (a0_large - a0_small) / sd_small),
        }
    return ref


def load_val_losses(run_dir: Path) -> dict:
    """Return dict[(phase, step)] -> val_loss."""
    out = {}
    vf = run_dir / 'logs' / 'val_full.jsonl'
    if not vf.exists():
        return out
    for line in vf.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get('val_loss') is not None:
            out[(r['phase'], int(r['step']))] = float(r['val_loss'])
    return out


def build_ckpt_entries(run_dir: Path, prefix: str, steps: list[int], include_decayed: bool):
    models_dir = run_dir / 'models'
    entries = []
    for s in sorted(set(steps)):
        p = models_dir / f'model_step{s:06d}.pth'
        if p.exists():
            entries.append((f'{prefix}_step{s}', 'stable', s, p))
    if include_decayed:
        pd_ckpt = models_dir / 'model_N002000_decayed.pth'
        if pd_ckpt.exists():
            entries.append((f'{prefix}_N2000_decayed', 'decay_N002000', 2000, pd_ckpt))
    return entries


def read_6task_scores(res_root: Path, label: str):
    scores = {}
    sds = {}
    timestamps = {}

    mdir = res_root / 'eval_tuned' / label
    for lkey, _, _, metric, _, _, _, _ in TASKS_6:
        if lkey in ('turning_chatter', 'mcmaster'):
            continue
        vals = []
        latest_m = 0.0
        for s in FAST_EVAL.VE.HEAD_SEEDS:
            f = mdir / f'seed_{s}' / lkey / 'results.json'
            if f.exists():
                d = json.loads(f.read_text())
                v = d.get(metric)
                if v is None and isinstance(d.get('test'), dict):
                    v = d['test'].get(metric)
                if v is not None:
                    vals.append(float(v))
                    latest_m = max(latest_m, f.stat().st_mtime)
        if len(vals) == len(FAST_EVAL.VE.HEAD_SEEDS):
            scores[lkey] = float(np.mean(vals))
            sds[lkey] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            timestamps[lkey] = datetime.fromtimestamp(latest_m, tz=KST).strftime('%Y-%m-%d %H:%M:%S KST')

    tc_meta = res_root / 'turning_chatter' / 'oof' / f'emb__{label}.json'
    if tc_meta.exists():
        d = json.loads(tc_meta.read_text())
        scores['turning_chatter'] = float(d['chunk_fw_mean'])
        sds['turning_chatter'] = float(d['chunk_fw_sd'])
        timestamps['turning_chatter'] = datetime.fromtimestamp(tc_meta.stat().st_mtime, tz=KST).strftime('%Y-%m-%d %H:%M:%S KST')

    mc_sum = res_root / 'mcmaster' / label / 'summary.csv'
    mc_pg = res_root / 'mcmaster' / label / 'per_group_metrics.csv'
    if mc_sum.exists():
        srow = pd.read_csv(mc_sum).iloc[0]
        scores['mcmaster'] = float(srow['cell_macro_mae'])
        sds['mcmaster'] = float(pd.read_csv(mc_pg)['mae'].std(ddof=1)) if mc_pg.exists() else np.nan
        timestamps['mcmaster'] = datetime.fromtimestamp(mc_sum.stat().st_mtime, tz=KST).strftime('%Y-%m-%d %H:%M:%S KST')

    return scores, sds, timestamps


def export_seed_tables(
    run_dir: Path,
    res_root: Path,
    out_dir: Path,
    mirror_dir: Path | None,
    prefix: str,
    seed: int,
    lr: str,
    entries: list,
):
    ref = load_small_reference()
    val_map = load_val_losses(run_dir)

    long_rows = []
    wide_rows = []
    for label, phase, step, ckpt_path in entries:
        val_loss = val_map.get((phase, step), np.nan)
        scores, sds, ts_map = read_6task_scores(res_root, label)
        z_small_list = []
        z_large_list = []

        wrow = {
            'label': label,
            'train_seed': seed,
            'lr': lr,
            'phase': phase,
            'step': step,
            'val_loss_65domain': val_loss,
            'n_tasks_complete': len(scores),
        }

        for lkey, skey, disp, metric, direction, sgn, n_units, proto in TASKS_6:
            rinfo = ref[lkey]
            val = scores.get(lkey, np.nan)
            sd = sds.get(lkey, np.nan)
            if np.isfinite(val):
                z_vs_s = float(sgn * (val - rinfo['a0_small']) / rinfo['sd_small'])
                z_vs_l = float(sgn * (val - rinfo['a0_large']) / rinfo['sd_small'])
                rel_vs_l = float(sgn * (val - rinfo['a0_large']) / abs(rinfo['a0_large']) * 100.0)
                z_small_list.append(z_vs_s)
                z_large_list.append(z_vs_l)
            else:
                z_vs_s = np.nan
                z_vs_l = np.nan
                rel_vs_l = np.nan

            wrow[f'{lkey}_raw'] = val
            wrow[f'{lkey}_z_vs_small'] = z_vs_s

            if np.isfinite(val):
                long_rows.append({
                    'label': label,
                    'size': 'large',
                    'arm': 'cpt',
                    'lr': lr,
                    'train_seed': seed,
                    'phase': phase,
                    'step': step,
                    'task': lkey,
                    'small_task_key': skey,
                    'metric_name': metric,
                    'direction': direction,
                    'mean': val,
                    'sd': sd,
                    'n_eval_units': n_units,
                    'protocol': proto,
                    'small_a0_ref': rinfo['a0_small'],
                    'large_a0_ref': rinfo['a0_large'],
                    'small_sd_seed': rinfo['sd_small'],
                    'z_vs_small_a0': z_vs_s,
                    'z_vs_large_a0': z_vs_l,
                    'rel_gain_vs_large_a0_pct': rel_vs_l,
                    'val_loss_65domain': val_loss,
                    'completed_at_kst': ts_map.get(lkey, ''),
                    'checkpoint': str(ckpt_path),
                })

        wrow['pooled_6task_z_vs_small'] = float(np.mean(z_small_list)) if len(z_small_list) == 6 else np.nan
        wrow['pooled_6task_z_vs_large'] = float(np.mean(z_large_list)) if len(z_large_list) == 6 else np.nan
        wrow['tasks_beating_small_a0'] = int(sum(z > 0 for z in z_small_list)) if len(z_small_list) == 6 else np.nan
        wide_rows.append(wrow)

    df_long = pd.DataFrame(long_rows)
    df_wide = pd.DataFrame(wide_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    f_long = out_dir / f'early_0_2k_s{seed}_6tasks_long.csv'
    f_wide = out_dir / f'early_0_2k_s{seed}_6tasks_summary.csv'
    df_long.to_csv(f_long.with_suffix('.csv.tmp'), index=False)
    f_long.with_suffix('.csv.tmp').replace(f_long)
    df_wide.to_csv(f_wide.with_suffix('.csv.tmp'), index=False)
    f_wide.with_suffix('.csv.tmp').replace(f_wide)

    if mirror_dir is not None and mirror_dir.resolve() != out_dir.resolve():
        mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f_long, mirror_dir / f_long.name)
        shutil.copy2(f_wide, mirror_dir / f_wide.name)

    print(f'\n=== [SUMMARY s{seed}] Common Small A0 = 0.00 (Public Large A0 = -2.45 z) ===', flush=True)
    for _, r in df_wide.iterrows():
        pz = r['pooled_6task_z_vs_small']
        vl = r['val_loss_65domain']
        pz_s = f'{pz:+6.3f}' if np.isfinite(pz) else '   -  '
        vl_s = f'{vl:.6f}' if np.isfinite(vl) else '   -    '
        wins = f"{int(r['tasks_beating_small_a0'])}/6" if np.isfinite(r['tasks_beating_small_a0']) else '-/6'
        print(f"  step={int(r['step']):4d} ({r['phase']:13s}) | val={vl_s} | pooled_6task_z={pz_s} ({wins}) | "
              f"coal={r['coal_fired_boiler_z_vs_small']:+5.2f} tc={r['turning_chatter_z_vs_small']:+5.2f} "
              f"mcm={r['mcmaster_z_vs_small']:+5.2f} hyd={r['hydraulic_system_z_vs_small']:+5.2f} "
              f"sam={r['samyang_z_vs_small']:+5.2f} tep={r['tep_z_vs_small']:+5.2f}", flush=True)
    print(f'>>> Wrote {f_long} ({len(df_long)} rows) & {f_wide} ({len(df_wide)} rows)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', default='3e-4')
    ap.add_argument('--steps', type=int, nargs='+', default=DEFAULT_STEPS)
    ap.add_argument('--include-decayed', action='store_true', default=True)
    ap.add_argument('--no-decayed', dest='include_decayed', action='store_false')
    ap.add_argument('--out-dir', default=str(HERE / 'results/rq1_large/early_0_2k'))
    ap.add_argument('--mirror-dir', default='/mnt/workspace/jaechan_lee/cpt_vs_scratch/results/rq1_large/early_0_2k')
    ap.add_argument('--tc-jobs', type=int, default=16)
    ap.add_argument('--target-bc', type=int, default=2048)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--export-only', action='store_true')
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    res_root = run_dir / 'eval_results'
    res_root.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None
    prefix = f'large_cpt_lr{args.lr}_early_0_2k_s{args.seed}'

    entries = build_ckpt_entries(run_dir, prefix, args.steps, args.include_decayed)
    if not entries:
        raise FileNotFoundError(f'No checkpoints found in {run_dir / "models"}')
    print(f'>>> Found {len(entries)} checkpoints to evaluate: {[e[0] for e in entries]}', flush=True)

    if not args.export_only:
        # Restrict Table-7 tasks to 4 tasks (skip sk_chemical) -> 6 canonical tasks total
        FAST_EVAL.VE.EVAL_TUNED_TASKS = [t for t in FAST_EVAL.VE.EVAL_TUNED_TASKS if t != 'sk_chemical']
        local_cache = f'/tmp/jaechan_large_early_0_2k_s{args.seed}_eval_cache'
        t_all = time.time()
        for idx, (label, phase, step, ckpt_path) in enumerate(entries, 1):
            print(f'\n====================================================================', flush=True)
            print(f'>>> [{idx}/{len(entries)}] EVAL 6-TASK: {label} (phase={phase}, step={step})', flush=True)
            print(f'====================================================================', flush=True)
            eval_argv = [
                'eval_large_ckpt_fast.py',
                '--label', label,
                '--checkpoint', str(ckpt_path),
                '--res-root', str(res_root),
                '--local-cache', local_cache,
                '--tc-jobs', str(args.tc_jobs),
                '--target-bc', str(args.target_bc),
                '--num-workers', str(args.num_workers),
            ]
            old_argv = sys.argv
            try:
                sys.argv = eval_argv
                FAST_EVAL.main()
            finally:
                sys.argv = old_argv

            export_seed_tables(run_dir, res_root, out_dir, mirror_dir, prefix, args.seed, args.lr, entries)
        print(f'\n>>> FINISHED ALL {len(entries)} CHECKPOINTS in {(time.time() - t_all) / 60:.1f} min', flush=True)
    else:
        export_seed_tables(run_dir, res_root, out_dir, mirror_dir, prefix, args.seed, args.lr, entries)


if __name__ == '__main__':
    main()
