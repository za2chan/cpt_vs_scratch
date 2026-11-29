#!/usr/bin/env python3
"""Evaluate 0.125 data-scaling checkpoints on all 7 pure manufacturing tasks using the EXACT RQ1 protocol:
  - 5 main tasks (eval_tuned / Table 7, 3 head seeds 42..44):
      tep, sk_chemical, hydraulic_system, samyang, coal_fired_boiler
  - 1 ext-grid task (eval_tuned_ext / run_eval_ext.py, extended LR grid up to 1.0, 3 head seeds 42..44):
      turning_chatter (predictions.npy saved for exact file-weighted turning_chatter_fw)
  - 1 battery SOC task:
      mcmaster_soc (LOCO 3-fold AVIcat Ridge, saves mcm_emb/*.npz + mcm_res/*.json)

Safe for concurrent execution (2-3 workers on one H200): each process uses a PID-scoped local cache dir
under /tmp so there is zero cache or flock contention.
"""
import argparse
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PRJ = Path('/mnt/workspace/jaechan_lee/project')
S = PRJ / 'cpt_vs_scratch'
HERE = Path(__file__).resolve().parent
ET = S / 'eval_tuned'
ETE = S / 'eval_tuned_ext'
FE = PRJ / 'final_encoder_evaluation'

sys.path.insert(0, str(ET))
import run_eval_tuned as RT  # noqa: E402
sys.path.insert(0, str(ETE))
import run_eval_ext as RE    # noqa: E402
sys.path.insert(0, str(FE / 'scripts'))
import fe_common as FC       # noqa: E402

MAIN_TASKS = ['tep', 'sk_chemical', 'hydraulic_system', 'samyang', 'coal_fired_boiler']
EXT_TASKS = ['turning_chatter']
MC_ALPHAS = [float(10 ** k) for k in np.arange(-3, 5.01, 0.5)]
MC_CELLS = ['m1000', 'm448-N', 'm80']


def eval_mcmaster_ridge_exact(emb_dict, W_mcm, A_mcm, s_mcm):
    """Exact LOCO 3-fold AVIcat Ridge matching aggregate_2k_to_128k.py / fe_heads.py."""
    cell_maes = {}
    for c in MC_CELLS:
        part = W_mcm[f'part_fold_{c}'].to_numpy()
        fi, vi, ti = (np.nonzero(part == q)[0] for q in ('fit', 'val', 'test'))
        s_fi = torch.from_numpy(s_mcm[fi]).cuda()
        s_vi = torch.from_numpy(s_mcm[vi]).cuda()
        ym = float(s_mcm[fi].mean())
        F = torch.from_numpy(
            np.hstack([A_mcm, emb_dict[f'v_{c}'].astype(np.float64), emb_dict[f'i_{c}'].astype(np.float64)])
        ).cuda()
        mu = F[fi].mean(0)
        sd = F[fi].std(0, unbiased=False)
        sd[sd == 0] = 1.0
        Zn = (F - mu) / sd
        U_, sv, Vh = torch.linalg.svd(Zn[fi], full_matrices=False)
        Uy = U_.T @ (s_fi - ym)
        tr = [
            (a, float(torch.abs(Zn[vi] @ (Vh.T @ (sv / (sv ** 2 + a) * Uy)) + ym - s_vi).mean().item()))
            for a in MC_ALPHAS
        ]
        bi = 0
        for j, (_, vm) in enumerate(tr):
            if vm <= tr[bi][1] + 1e-12:
                bi = j
        best_a, best_v = tr[bi]
        w = Vh.T @ (sv / (sv ** 2 + best_a) * Uy)
        pred = (Zn[ti] @ w + ym).cpu().numpy()
        tmae = float(np.mean(np.abs(pred - s_mcm[ti])))
        cell_maes[c] = {'test_mae': tmae, 'val_mae': best_v, 'best_alpha': best_a}
    macro_mae = float(np.mean([v['test_mae'] for v in cell_maes.values()]))
    return {'cell_macro_mae': macro_mae, 'cells': cell_maes}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True, help='Training run dir containing models/model_N*.pth')
    ap.add_argument('--label-prefix', required=True, help='e.g. f0.125_A1_s0')
    ap.add_argument('--budgets', type=int, nargs='+', required=True)
    ap.add_argument('--out-dir', default=str(HERE / 'results'))
    ap.add_argument('--local-cache', default=os.environ.get('LOCAL_CACHE', f'/tmp/jaechan_ds125_eval_{os.getpid()}'))
    ap.add_argument('--skip-ext', action='store_true', help='Skip legacy Table-7 turning_chatter (use Q2 TC instead)')
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    main_res = out_dir / 'eval_main'
    ext_res = out_dir / 'eval_ext'
    mcm_emb_dir = out_dir / 'mcm_emb'
    mcm_res_dir = out_dir / 'mcm_res'
    for d in (main_res, ext_res, mcm_emb_dir, mcm_res_dir):
        d.mkdir(parents=True, exist_ok=True)

    local_cache = Path(args.local_cache)
    local_cache.mkdir(parents=True, exist_ok=True)

    p_main = json.loads((ET / 'protocol.json').read_text())
    p_ext = json.loads((ETE / 'protocol.json').read_text())

    # Pre-load McMaster data once
    W_mcm = pd.read_csv(FE / 'task_data/mcmaster/units.csv')
    tj_mcm = json.load(open(FE / 'task_data/mcmaster/task.json'))
    Xv_mcm, Xi_mcm = np.load(tj_mcm['Xv']), np.load(tj_mcm['Xi'])
    A_mcm = W_mcm[['v_last', 'v_mean']].to_numpy(dtype=np.float64)
    s_mcm = W_mcm.soc_pct.to_numpy(dtype=np.float64)

    prepared_main, prepared_ext = {}, {}

    try:
        for budget in args.budgets:
            label = f'{args.label_prefix}_N{budget}'
            ckpt_path = run_dir / 'models' / f'model_N{budget:06d}.pth'
            if not ckpt_path.is_file():
                raise FileNotFoundError(f'Missing checkpoint: {ckpt_path}')
            ckpt = str(ckpt_path.resolve())
            prov_main = RT.model_provenance(p_main, ckpt)
            prov_ext = RE.model_provenance(p_ext, ckpt)

            # A. Main 5 tasks (exact eval_tuned Table 7 protocol)
            mroot = main_res / label
            mroot.mkdir(parents=True, exist_ok=True)
            if not (mroot / 'model.json').exists():
                RT.atomic_json(mroot / 'model.json', {
                    'label': label, 'provenance': prov_main, 'hostname': socket.gethostname(),
                    'gpu': torch.cuda.get_device_name(0),
                })
            for task in MAIN_TASKS:
                if task not in prepared_main:
                    prepared_main[task] = RT.prepare_task(task, p_main)
                for subtask, ds, meta, kind in prepared_main[task]:
                    if all((mroot / f'seed_{s}' / subtask / 'results.json').exists() for s in p_main['head_seeds']):
                        print(f'SKIP complete: {label}/{subtask}', flush=True)
                        continue
                    t0 = time.time()
                    croot = local_cache / 'main'
                    cache, info = RT.ensure_cache(subtask, ds, meta, kind, p_main, label, prov_main, croot)
                    for hs, out, metrics in RT.tune_and_evaluate(cache, p_main, kind, subtask, p_main['head_seeds'], mroot, False):
                        RT.atomic_json(out / 'results.json', {
                            **metrics, 'task': subtask, 'kind': kind, 'label': label,
                            'head_seed': hs, 'namespace': 'ds125_main', 'provenance': prov_main,
                            'extract_seconds': info['extract_seconds'], 'cache_bytes': info['cache_bytes'],
                        })
                    shutil.rmtree(croot / label / subtask, ignore_errors=True)
                    print(f'DONE {label}/{subtask} in {time.time() - t0:.1f}s', flush=True)

            # B. Turning Chatter (exact eval_tuned_ext extended LR grid up to 1.0 via run_eval_ext!)
            if not args.skip_ext:
                eroot = ext_res / label
                eroot.mkdir(parents=True, exist_ok=True)
                if not (eroot / 'model.json').exists():
                    RE.atomic_json(eroot / 'model.json', {
                        'label': label, 'provenance': prov_ext, 'hostname': socket.gethostname(),
                        'gpu': torch.cuda.get_device_name(0),
                    })
                for task in EXT_TASKS:
                    if task not in prepared_ext:
                        prepared_ext[task] = RE.prepare_task(task, p_ext)
                    for subtask, ds, meta, kind in prepared_ext[task]:
                        if all((eroot / f'seed_{s}' / subtask / 'results.json').exists() for s in p_ext['head_seeds']):
                            print(f'SKIP complete: {label}/{subtask} (ext)', flush=True)
                            continue
                        t0 = time.time()
                        croot = local_cache / 'ext'
                        cache, info = RE.ensure_cache(subtask, ds, meta, kind, p_ext, label, prov_ext, croot)
                        for hs, out, metrics in RE.tune_and_evaluate(cache, p_ext, kind, subtask, p_ext['head_seeds'], eroot, False):
                            RE.atomic_json(out / 'results.json', {
                                **metrics, 'task': subtask, 'kind': kind, 'label': label,
                                'head_seed': hs, 'namespace': 'ds125_ext', 'provenance': prov_ext,
                                'extract_seconds': info['extract_seconds'], 'cache_bytes': info['cache_bytes'],
                            })
                        shutil.rmtree(croot / label / subtask, ignore_errors=True)
                        print(f'DONE {label}/{subtask} (ext) in {time.time() - t0:.1f}s', flush=True)

            # C. McMaster Battery SOC (exact LOCO 3-fold AVIcat Ridge)
            mcm_res_f = mcm_res_dir / f'{label}.json'
            mcm_emb_f = mcm_emb_dir / f'{label}.npz'
            if mcm_res_f.exists() and mcm_emb_f.exists():
                print(f'SKIP complete: {label}/mcmaster', flush=True)
            else:
                t0 = time.time()
                if mcm_emb_f.exists():
                    emb = dict(np.load(mcm_emb_f))
                else:
                    model = RT.load_encoder({'size': 'small', 'hf_revision': FC.REV['small']}, ckpt)
                    emb = {}
                    for ch, X in (('v', Xv_mcm), ('i', Xi_mcm)):
                        for c in MC_CELLS:
                            fit = (W_mcm[f'part_fold_{c}'] == 'fit').to_numpy()
                            mu, sd = float(X[fit].mean()), float(X[fit].std())
                            emb[f'{ch}_{c}'] = FC.enc_windows(model, ((X - mu) / sd).astype(np.float32))
                            emb[f'scaler_{ch}_{c}'] = np.array([mu, sd])
                    FC.atomic_save(mcm_emb_f, **emb,
                                   unit_id=W_mcm.window_id.to_numpy().astype(str),
                                   group_id=W_mcm.cell_id.to_numpy().astype(str))
                    del model
                    torch.cuda.empty_cache()
                res = eval_mcmaster_ridge_exact(emb, W_mcm, A_mcm, s_mcm)
                res['label'] = label
                res['ckpt'] = ckpt
                RT.atomic_json(mcm_res_f, res)
                print(f'DONE {label}/mcmaster MAE={res["cell_macro_mae"]:.4f} in {time.time() - t0:.1f}s', flush=True)
    finally:
        shutil.rmtree(local_cache, ignore_errors=True)

    print(f'ALL EVALUATIONS FOR {args.label_prefix} ({args.budgets}) COMPLETE!', flush=True)


if __name__ == '__main__':
    main()
