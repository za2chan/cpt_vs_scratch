#!/usr/bin/env python3
"""Coal-fired boiler: multi-seed head tuning (select (lr, bs) by MEAN val over several tune seeds).

Same Table-7 grid / head / schedule / data split as eval_large_ckpt_fast.py; only the selection rule differs:
  original : argmax val over 1 tune seed (42)
  this     : argmax mean val over --tune-seeds (default 42 43 44)
Final test: refit 5 head seeds (protocol head_seeds) at the selected config.
All outputs go to --out-root (local disk). Read-only on NFS.
"""
import argparse, json, math, os, sys, time
from pathlib import Path

L = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/large_cpt_64k')
sys.path.insert(0, str(L))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import eval_large_ckpt_fast as FE  # noqa: E402

TASK = 'coal_fired_boiler'   # default; override with --task (Table-7 task)


def jdump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def run_one(label, checkpoint, size, out_root: Path, tune_seeds, target_bc, task=TASK):
    TASK = task
    out = out_root / label / TASK
    if (out / 'summary.json').exists():
        print(f'SKIP {label} (done)', flush=True)
        return json.loads((out / 'summary.json').read_text())
    t0 = time.time()
    p = FE.VE.load_protocol(size)
    head_seeds = p['head_seeds']
    model = FE.load_fast_encoder(p, checkpoint, use_compile=False)
    (sub, ds, meta, kind), = [x for x in FE.R.prepare_task(TASK, p) if x[0] == TASK]
    gpu, ext_secs, cache_bytes, ext_bs = FE.extract_table7_to_gpu(model, ds, kind, target_bc=target_bc, num_workers=0)
    del model
    torch.cuda.empty_cache()
    nout = meta['num_classes'] if kind == 'classification' else p['horizons'][TASK]
    metric = 'macro_f1' if kind == 'classification' else 'mse'
    print(f'[{label}] extracted in {sum(ext_secs.values()):.1f}s ({cache_bytes/1024**3:.2f} GiB)', flush=True)

    t = p['tuning']
    grid = [(lr, bs) for lr in t['lrs'] for bs in t[kind]['batch_sizes']]
    trials = []
    tune_path = out / 'tuning_trials.json'
    if tune_path.exists():
        trials = json.loads(tune_path.read_text())
    done = {(r['lr'], r['batch_size'], r['seed']) for r in trials}
    for seed in tune_seeds:
        for lr, bs in grid:
            if (lr, bs, seed) in done:
                continue
            try:
                head, info, hist = FE.fit_head_gpu(gpu, p, kind, nout, seed, lr, bs)
                rec = {k: info[k] for k in ('lr', 'batch_size', 'seed', 'val_score', 'best_epoch', 'epochs_run', 'seconds')}
                del head
            except FloatingPointError as e:
                rec = {'lr': lr, 'batch_size': bs, 'seed': seed, 'val_score': float('-inf'), 'failed': str(e)}
            trials.append(rec)
            print(f'  tune s{seed} lr={lr:g} bs={bs}: val {rec["val_score"]:.5f} ep{rec.get("best_epoch")}', flush=True)
        jdump(tune_path, trials)

    # aggregate
    agg = []
    for lr, bs in grid:
        v = [r['val_score'] for r in trials if r['lr'] == lr and r['batch_size'] == bs and r['seed'] in tune_seeds]
        ep = [r.get('best_epoch') for r in trials if r['lr'] == lr and r['batch_size'] == bs and r['seed'] in tune_seeds]
        agg.append({'lr': lr, 'batch_size': bs, 'val_mean': float(np.mean(v)), 'val_sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                    'val_per_seed': v, 'best_epochs': ep})
    sel = max(agg, key=lambda a: a['val_mean'])
    s42 = [r for r in trials if r['seed'] == 42]
    single = max(s42, key=lambda r: r['val_score']) if s42 else None

    # final test at selected config
    res = []
    for seed in head_seeds:
        head, info, hist = FE.fit_head_gpu(gpu, p, kind, nout, seed, sel['lr'], sel['batch_size'])
        tm, _, pred, y = FE.evaluate_gpu(head, gpu['test'], kind, nout, return_arrays=True)
        res.append({'seed': seed, **{k: float(v) for k, v in tm.items() if isinstance(v, (int, float))},
                    'best_epoch': info['best_epoch'], 'val_score': info['val_score']})
        print(f'  test s{seed} @ lr={sel["lr"]:g} bs={sel["batch_size"]}: {metric} {tm[metric]:.5f}', flush=True)
        del head
    mses = [r[metric] for r in res]
    summary = {
        'label': label, 'checkpoint': checkpoint, 'size': size, 'task': TASK,
        'rule': f'argmax mean val over tune seeds {tune_seeds}',
        'selected_lr': sel['lr'], 'selected_batch_size': sel['batch_size'],
        'selected_val_mean': sel['val_mean'], 'selected_val_sd': sel['val_sd'], 'selected_best_epochs': sel['best_epochs'],
        'single_seed42_choice': {'lr': single['lr'], 'batch_size': single['batch_size'], 'val': single['val_score'],
                                 'best_epoch': single.get('best_epoch')} if single else None,
        'test_metric': metric, f'test_{metric}_mean': float(np.mean(mses)), f'test_{metric}_sd': float(np.std(mses, ddof=1)),
        'test_per_seed': res, 'grid_agg': agg,
        'minutes': (time.time() - t0) / 60,
    }
    jdump(out / 'summary.json', summary)
    del gpu
    torch.cuda.empty_cache()
    print(f'[{label}] DONE sel lr={sel["lr"]:g}/{sel["batch_size"]} (seed42 rule: {summary["single_seed42_choice"]}) '
          f'test {metric} {summary[f"test_{metric}_mean"]:.5f}±{summary[f"test_{metric}_sd"]:.5f} in {summary["minutes"]:.1f} min', flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', required=True, help='JSON list of {label, checkpoint, size}')
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--tune-seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--target-bc', type=int, default=2048)
    ap.add_argument('--task', default=TASK, help='Table-7 task (default coal_fired_boiler)')
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs).read_text())
    rows = []
    for j in jobs:
        s = run_one(j['label'], j['checkpoint'], j['size'], Path(a.out_root), a.tune_seeds, a.target_bc, a.task)
        m = s.get('test_metric', 'mse')
        rows.append({k: s[k] for k in ('label', 'size', 'selected_lr', 'selected_batch_size', 'selected_val_mean',
                                        f'test_{m}_mean', f'test_{m}_sd')} | {
            'seed42_rule_lr': (s['single_seed42_choice'] or {}).get('lr'),
            'seed42_rule_bs': (s['single_seed42_choice'] or {}).get('batch_size')})
        import csv
        with open(Path(a.out_root) / 'coal_multiseed_summary.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
