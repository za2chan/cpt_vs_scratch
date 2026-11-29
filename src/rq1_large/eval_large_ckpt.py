#!/usr/bin/env python3
"""Evaluate MOMENT-1-Large CPT checkpoints using the exact final_retrain_v3_eval 7-task protocol,
and print a direct comparison against Public MOMENT-Large (vanilla) and v3_large (11.8k / 2 ep).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', '/mnt/workspace/jaechan_lee/.cache/huggingface')

PRJ = Path('/mnt/workspace/jaechan_lee/project')
HERE = Path(__file__).resolve().parent
V3_EVAL_DIR = PRJ / 'final_retrain_v3_eval'

sys.path.insert(0, str(V3_EVAL_DIR))
import run_v3_eval as VE  # noqa: E402


def summarize_against_v3(res_root: Path, labels: list):
    ref_csv = V3_EVAL_DIR / 'results/comparison_vs_vanilla.csv'
    ref = pd.read_csv(ref_csv)
    ref = ref[ref['size'] == 'large'].set_index('task')

    tasks_meta = [
        ('tep', 'macro_f1', 'higher'),
        ('sk_chemical', 'macro_f1', 'higher'),
        ('hydraulic_system', 'macro_f1', 'higher'),
        ('turning_chatter', 'chunk_fw', 'higher'),
        ('samyang', 'mse', 'lower'),
        ('coal_fired_boiler', 'mse', 'lower'),
        ('mcmaster', 'cell_macro_mae', 'lower'),
    ]

    def read_score(label, task, metric):
        if task == 'turning_chatter':
            f = res_root / 'turning_chatter/oof' / f'emb__{label}.json'
            if not f.exists():
                return None
            d = json.loads(f.read_text())
            for k in ('chunk_fw_mean', 'chunk_fw', 'mean_chunk_fw'):
                if k in d:
                    return float(d[k])
            if 'per_repeat' in d:
                return float(np.mean([r.get('chunk_fw', r.get('f1', np.nan)) for r in d['per_repeat']]))
            return None
        if task == 'mcmaster':
            f = res_root / 'mcmaster' / label / 'meta.json'
            if not f.exists():
                f = res_root / 'mcmaster' / f'{label}.json'
            if not f.exists():
                return None
            return float(json.loads(f.read_text())['summary']['cell_macro_mae'])
        mdir = res_root / 'eval_tuned' / label
        if not mdir.exists():
            return None
        vals = []
        for s in VE.HEAD_SEEDS:
            f = mdir / f'seed_{s}' / task / 'results.json'
            if f.exists():
                d = json.loads(f.read_text())
                v = d.get(metric)
                if v is None and isinstance(d.get('test'), dict):
                    v = d['test'].get(metric)
                if v is None:
                    for k in (metric, 'test_macro_f1', 'test_mse', 'f1_macro', 'macro_f1', 'mse'):
                        if k in d:
                            v = d[k]
                            break
                if v is not None:
                    vals.append(float(v))
        return float(np.mean(vals)) if vals else None

    print('\n================ MOMENT-1-LARGE CPT COMPARISON (7 Mfg Tasks) ================')
    hdr = f'{"Task":18s} | {"Vanilla":>8s} | {"v3(11.8k)":>9s}'
    for lb in labels:
        hdr += f' | {lb:>14s}'
    print(hdr)
    print('-' * len(hdr))
    for task, metric, direction in tasks_meta:
        v_van = float(ref.loc[task, 'vanilla_mean'])
        v_v3 = float(ref.loc[task, 'v3_mean'])
        line = f'{task:18s} | {v_van:8.4f} | {v_v3:9.4f}'
        for lb in labels:
            sc = read_score(lb, task, metric)
            if sc is None:
                line += f' | {"-":>14s}'
            else:
                rel = ((sc - v_van) / abs(v_van) * 100.0) if direction == 'higher' else ((v_van - sc) / abs(v_van) * 100.0)
                line += f' | {sc:7.4f}({rel:+5.1f}%)'
        print(line)
    print('=============================================================================\n', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--label', required=True, help='e.g. large_cpt_lr1e-5_s0_N32000')
    ap.add_argument('--checkpoint', required=True, help='Path to model_N*.pth')
    ap.add_argument('--res-root', default=str(HERE / 'results'))
    ap.add_argument('--local-cache', default=os.environ.get('LOCAL_CACHE', '/tmp/jaechan_large_cpt_eval_cache'))
    ap.add_argument('--tc-jobs', type=int, default=16)
    ap.add_argument('--compare-labels', nargs='*', default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')

    res_root = Path(args.res_root)
    cache_root = Path(args.local_cache)
    res_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    # Redirect run_v3_eval roots so existing final_retrain_v3_eval/results stays untouched
    VE.RES_ROOT = res_root
    VE.CACHE_ROOT = cache_root

    ckpt = str(Path(args.checkpoint).resolve())
    assert Path(ckpt).is_file(), f'Missing checkpoint: {ckpt}'

    print(f'\n>>> START 7-TASK EVAL: {args.label} ({ckpt})', flush=True)
    t0 = time.time()
    VE.eval_turning_chatter_q2(args.label, 'large', ckpt, n_jobs=args.tc_jobs)
    VE.eval_mcmaster(args.label, 'large', ckpt)
    VE.eval_table7_tasks(args.label, 'large', ckpt, VE.EVAL_TUNED_TASKS, keep_cache=False)
    print(f'>>> FINISHED {args.label} in {(time.time() - t0) / 60:.1f} min', flush=True)

    comp = args.compare_labels if args.compare_labels else [args.label]
    summarize_against_v3(res_root, comp)


if __name__ == '__main__':
    main()
