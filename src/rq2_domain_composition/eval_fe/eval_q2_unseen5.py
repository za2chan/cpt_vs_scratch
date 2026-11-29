#!/usr/bin/env python3
"""GPU-cached Table 7 frozen-encoder evaluator for Q2 (M/B/MB x CPT/Scratch x 3 seeds x 7 budgets)
on the 5 unseen manufacturing downstream domains:
  - tep (classification, Macro-F1)
  - sk_chemical (classification, Macro-F1)
  - hydraulic_system (classification, Macro-F1)
  - samyang (forecasting, MSE)
  - coal_fired_boiler (forecasting, MSE)

Mathematically identical to cpt_vs_scratch/eval_tuned/run_eval_tuned.py (Table 7 protocol),
but keeps extracted float16 embeddings in GPU memory and slices directly on GPU to eliminate
disk mmap & CPU-GPU DataLoader bottlenecks.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

EVAL_ROOT = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/eval_tuned')
sys.path.insert(0, str(EVAL_ROOT / 'vendor'))
sys.path.insert(0, str(EVAL_ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

import run_eval_tuned as ref
from mfm.models.moment.embedding_cache import _run_frozen_encoder
from mfm.runner import set_seed

UNSEEN5_TASKS = ['samyang', 'coal_fired_boiler', 'tep', 'sk_chemical', 'hydraulic_system']
SPLITS = ('train', 'val', 'test')
RUNS_ROOT = Path('/mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy/runs/main')
OUT_ROOT = Path('/mnt/workspace/jaechan_lee/project/final_encoder_evaluation/results/q2_unseen5')


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def build_base_model(p):
    from momentfm import MOMENTPipeline
    from huggingface_hub import snapshot_download
    model_id = f"AutonLab/MOMENT-1-{p['size']}"
    snapshot = snapshot_download(model_id, revision=p['hf_revision'], local_files_only=True)
    set_seed(0)
    model = MOMENTPipeline.from_pretrained(
        snapshot,
        model_kwargs={
            'task_name': 'reconstruction',
            'freeze_encoder': True,
            'freeze_embedder': True,
            'freeze_head': True,
        },
    )
    model.init()
    model.eval().requires_grad_(False)
    model.to('cuda')
    if hasattr(model.encoder, 'gradient_checkpointing_disable'):
        model.encoder.gradient_checkpointing_disable()
    vanilla_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return model, vanilla_state


def load_weights_into_model(model, vanilla_state, checkpoint: str):
    if checkpoint == 'vanilla':
        model.load_state_dict(vanilla_state, strict=True)
    else:
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck
        current = model.state_dict()
        wanted = ref.check_encoder_state(set(current), {k: v.shape for k, v in current.items()}, state)
        model.load_state_dict(wanted, strict=False)
    model.eval().requires_grad_(False)


def prepare_all_tasks(p):
    """Prepare the 5 tasks once and keep datasets in memory."""
    prepared = []
    for task in UNSEEN5_TASKS:
        for subtask, ds, meta, kind in ref.prepare_task(task, p):
            nout = meta['num_classes'] if kind == 'classification' else p['horizons'][task]
            # Pre-create deterministic DataLoaders (extraction only)
            prepared.append({
                'task': task,
                'subtask': subtask,
                'ds': ds,
                'meta': meta,
                'kind': kind,
                'nout': nout,
            })
    return prepared


@torch.inference_mode()
def extract_to_gpu(model, ds_dict, kind: str, batch_size: int):
    """Extract frozen embeddings for train/val/test directly into GPU memory (float16 x)."""
    gpu_splits = {}
    ext_secs = {}
    for split in SPLITS:
        ds = ds_dict[split]
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
        xs, ys, means, stds = [], [], [], []
        torch.cuda.synchronize()
        t0 = time.time()
        for x, y, mask in loader:
            x = x.cuda(non_blocking=True).float()
            mask = mask.cuda(non_blocking=True).long()
            if x.shape[-1] % 8:
                pad = 512 - x.shape[-1]
                x = torch.nn.functional.pad(x, (pad, 0))
                mask = torch.nn.functional.pad(mask, (pad, 0))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc, mean, std = _run_frozen_encoder(model, x, mask, task=kind)
            if kind == 'classification':
                feat = enc.float().mean(dim=2).permute(0, 2, 1).flatten(1).to(torch.float16)
                xs.append(feat)
                ys.append(y.cuda(non_blocking=True).long())
            else:
                feat = enc.float().flatten(2).to(torch.float16)
                xs.append(feat)
                ys.append(y.cuda(non_blocking=True).float())
                means.append(mean.float())
                stds.append(std.float())
        torch.cuda.synchronize()
        ext_secs[split] = time.time() - t0
        entry = {'x': torch.cat(xs, dim=0), 'y': torch.cat(ys, dim=0)}
        if kind == 'forecasting':
            entry['mean'] = torch.cat(means, dim=0)
            entry['std'] = torch.cat(stds, dim=0)
        for k, v in entry.items():
            if not torch.isfinite(v).all():
                raise ValueError(f'Non-finite extracted value in {split}/{k}')
        gpu_splits[split] = entry
    return gpu_splits, ext_secs


def build_head(p, in_dim, nout, seed):
    set_seed(seed)
    head = nn.Sequential(nn.Dropout(p['head']['dropout']), nn.Linear(in_dim, nout)).cuda()
    return head


def forward_gpu(head, x, y, kind, mean=None, std=None):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = head(x.float())
    pred = pred.float()
    if kind == 'forecasting':
        pred = pred * std + mean
    loss = (nn.functional.cross_entropy(pred, y) if kind == 'classification'
            else nn.functional.mse_loss(pred, y))
    return pred, loss


@torch.no_grad()
def evaluate_gpu(head, split_data, kind, nout, batch_size=256):
    head.eval()
    x_all = split_data['x']
    y_all = split_data['y']
    n = x_all.shape[0]
    preds = []
    for i in range(0, n, batch_size):
        xb = x_all[i:i + batch_size]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = head(xb.float())
        pred = pred.float()
        if kind == 'forecasting':
            pred = pred * split_data['std'][i:i + batch_size] + split_data['mean'][i:i + batch_size]
            preds.append(pred.cpu().numpy())
        else:
            preds.append(pred.argmax(-1).cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    y = y_all.cpu().numpy()
    if kind == 'classification':
        m = {
            'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=list(range(nout)), average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y, pred, labels=list(range(nout)), average='weighted', zero_division=0)),
        }
        score = m['macro_f1']
    else:
        err = pred.astype('float64') - y
        m = {'mse': float(np.mean(err ** 2)), 'mae': float(np.mean(np.abs(err)))}
        m['rmse'] = m['mse'] ** 0.5
        score = -m['mse']
    return m, score


def fit_head_gpu(gpu_splits, p, kind, nout, seed, lr, batch_size):
    t = p['tuning']
    k = t[kind]
    tr = gpu_splits['train']
    va = gpu_splits['val']
    n_train = tr['x'].shape[0]
    in_dim = tr['x'].shape[-1]

    head = build_head(p, in_dim, nout, seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=p['weight_decay'])
    epochs = k['epochs']
    n_batches = (n_train + batch_size - 1) // batch_size
    sched = None
    if k['schedule'] == 'onecycle':
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=epochs * n_batches, pct_start=k['pct_start']
        )
    elif k['schedule'] != 'constant':
        raise ValueError(k['schedule'])

    best, best_state, best_epoch, bad = -np.inf, None, 0, 0
    t0 = time.time()
    for epoch in range(epochs):
        head.train()
        # Use CPU randperm to match PyTorch DataLoader RandomSampler RNG exactly
        perm = torch.randperm(n_train).cuda(non_blocking=True)
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            if kind == 'forecasting':
                _, loss = forward_gpu(head, tr['x'][idx], tr['y'][idx], kind, tr['mean'][idx], tr['std'][idx])
            else:
                _, loss = forward_gpu(head, tr['x'][idx], tr['y'][idx], kind)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), t['grad_clip'])
            opt.step()
            if sched is not None:
                sched.step()
        _, score = evaluate_gpu(head, va, kind, nout)
        if score > best:
            best, best_epoch, bad = score, epoch + 1, 0
            best_state = {nm: v.detach().clone() for nm, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= k['patience']:
                break
    head.load_state_dict(best_state)
    info = {
        'lr': lr, 'batch_size': batch_size, 'seed': seed,
        'best_epoch': best_epoch, 'epochs_run': epoch + 1,
        'val_score': float(best), 'seconds': time.time() - t0,
    }
    return head, info


def eval_checkpoint(model, vanilla_state, prepared_tasks, p, label, checkpoint, ext_bs):
    t_ckpt = time.time()
    load_weights_into_model(model, vanilla_state, checkpoint)
    t = p['tuning']
    seeds = p['head_seeds']
    results = {
        'label': label,
        'checkpoint': checkpoint,
        'ext_batch_size': ext_bs,
        'tasks': {},
    }
    for item in prepared_tasks:
        subtask = item['subtask']
        kind = item['kind']
        nout = item['nout']
        gpu_splits, ext_secs = extract_to_gpu(model, item['ds'], kind, ext_bs)

        grid = [(lr, bs) for lr in t['lrs'] for bs in t[kind]['batch_sizes']]
        best = None
        tune_secs = 0.0
        for lr, bs in grid:
            try:
                head, info = fit_head_gpu(gpu_splits, p, kind, nout, t['tune_seed'], lr, bs)
                tune_secs += info['seconds']
                if best is None or info['val_score'] > best[1]['val_score']:
                    best = (head, info)
            except FloatingPointError:
                pass
        if best is None:
            raise RuntimeError(f'{label}/{subtask}: all tuning trials failed')

        sel_lr = best[1]['lr']
        sel_bs = best[1]['batch_size']
        seed_metrics = {}
        for seed in seeds:
            if seed == t['tune_seed']:
                head, info = best
            else:
                head, info = fit_head_gpu(gpu_splits, p, kind, nout, seed, sel_lr, sel_bs)
            tm, _ = evaluate_gpu(head, gpu_splits['test'], kind, nout)
            seed_metrics[str(seed)] = {**tm, 'best_epoch': info['best_epoch'], 'val_score': info['val_score']}

        primary_key = 'macro_f1' if kind == 'classification' else 'mse'
        vals = [seed_metrics[str(s)][primary_key] for s in seeds]
        results['tasks'][subtask] = {
            'kind': kind,
            'primary_metric': primary_key,
            'mean': float(np.mean(vals)),
            'sd': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            'selected_lr': sel_lr,
            'selected_batch_size': sel_bs,
            'seeds': seed_metrics,
            'extract_seconds': sum(ext_secs.values()),
            'tune_seconds': tune_secs,
        }
        del gpu_splits
        torch.cuda.empty_cache()

    results['total_seconds'] = time.time() - t_ckpt
    return results


def build_q2_manifest():
    items = []
    # Order: prioritized budgets first (16k, 64k, 32k, 4k, 8k, 2k, 1k) so key budgets finish earliest
    budgets = [16000, 64000, 32000, 4000, 8000, 2000, 1000]
    for b in budgets:
        for c in ['M', 'B', 'MB']:
            for a in ['CPT', 'SCR']:
                for s in [0, 1, 2]:
                    arm_name = 'CPT' if a == 'CPT' else 'Scratch'
                    label = f'{c}_{arm_name}_s{s}_N{b:06d}'
                    ckpt = str(RUNS_ROOT / f'{c}_{a}_s{s}_lr1e-3' / 'models' / f'model_N{b:06d}.pth')
                    items.append({'corpus': c, 'arm': arm_name, 'seed': s, 'N': b, 'label': label, 'checkpoint': ckpt})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify-a0', action='store_true', help='Run on vanilla (A0) and compare to eval_tuned A0')
    ap.add_argument('--ext-bs', type=int, default=256, help='Extraction batch size (default 256)')
    ap.add_argument('--limit', type=int, default=0, help='Optional limit on number of checkpoints to run')
    ap.add_argument('--shard', type=str, default='', help='Optional shard spec idx/total, e.g. 0/2 or 1/2')
    args = ap.parse_args()

    p = json.loads((EVAL_ROOT / 'protocol.json').read_text())
    print('Preparing 5 unseen manufacturing tasks...', flush=True)
    prepared_tasks = prepare_all_tasks(p)
    print('Loading base MOMENT-1-small model...', flush=True)
    model, vanilla_state = build_base_model(p)

    if args.verify_a0:
        res = eval_checkpoint(model, vanilla_state, prepared_tasks, p, 'A0', 'vanilla', args.ext_bs)
        ref_base = EVAL_ROOT / 'results/fb14112cabd84c55/A0'
        print(f'\n=== A0 Verification (total {res["total_seconds"]:.1f}s) ===', flush=True)
        for t in UNSEEN5_TASKS:
            r_new = res['tasks'][t]
            pk = r_new['primary_metric']
            ref_vals = [json.loads((ref_base / f'seed_{s}/{t}/results.json').read_text())[pk] for s in p['head_seeds']]
            ref_mean = float(np.mean(ref_vals))
            ref_lr = json.loads((ref_base / f'seed_42/{t}/results.json').read_text())['selected_lr']
            ref_bs = json.loads((ref_base / f'seed_42/{t}/results.json').read_text())['selected_batch_size']
            diff = r_new['mean'] - ref_mean
            print(f'{t:18s} NEW={r_new["mean"]:.6f} (lr={r_new["selected_lr"]:g},bs={r_new["selected_batch_size"]}) '
                  f'REF={ref_mean:.6f} (lr={ref_lr:g},bs={ref_bs}) diff={diff:+.6f} '
                  f'ext={r_new["extract_seconds"]:.1f}s tune={r_new["tune_seconds"]:.1f}s', flush=True)
        atomic_json(OUT_ROOT / 'a0_verify.json', res)
        return

    manifest = build_q2_manifest()
    if args.shard:
        s_idx, s_tot = map(int, args.shard.split('/'))
        manifest = [m for i, m in enumerate(manifest) if i % s_tot == s_idx]
        print(f'Shard {s_idx}/{s_tot}: {len(manifest)} checkpoints', flush=True)
    per_dir = OUT_ROOT / 'per_checkpoint'
    per_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    ran = 0
    for idx, item in enumerate(manifest, 1):
        out_path = per_dir / f'{item["label"]}.json'
        if out_path.exists():
            done += 1
            continue
        res = eval_checkpoint(model, vanilla_state, prepared_tasks, p, item['label'], item['checkpoint'], args.ext_bs)
        res.update({k: item[k] for k in ('corpus', 'arm', 'seed', 'N')})
        atomic_json(out_path, res)
        done += 1
        ran += 1
        summary_str = ' '.join(f'{t[:3]}={res["tasks"][t]["mean"]:.4f}' for t in UNSEEN5_TASKS)
        print(f'[{done:3d}/{len(manifest)}] {item["label"]:24s} ({res["total_seconds"]:5.1f}s) {summary_str}', flush=True)
        if args.limit and ran >= args.limit:
            break
    print(f'FINISHED: {done}/{len(manifest)} checkpoints completed.', flush=True)


if __name__ == '__main__':
    main()
